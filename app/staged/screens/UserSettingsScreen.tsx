import React from 'react';
import {
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import {
  ICON_APPEARANCE_MUTED,
  ICON_BODY_INK,
  ICON_CHEVRON_LEFT_INK,
  ICON_CHEVRON_RIGHT_INK,
  ICON_MEASURE_MUTED,
  ICON_QUEUE_INK,
  ICON_SLIDERS_MUTED,
} from '../components/StudioIcons';import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';

export interface UserSettingsScreenProps {
  onBack: () => void;
  onAvatarUpload: () => void;
  onOpenGarmentQueue: () => void;
  /** Opens Style Preferences (Style Prefs v1 — was a disabled SOON row). */
  onOpenStylePreferences?: () => void;
  /** Live count of enabled styles for the row subtitle (0 when unset). */
  stylePrefsCount?: number;
  /** Opens the Hairstyle picker (Hairstyles v1.1 — always openable). */
  onOpenHairstyles?: () => void;
  /** Current hair label for the row detail ('Buzz · Black', or '' unset). */
  hairPrefLabel?: string;
  /** Opens Body Measurements (Body Meas v1). */
  onOpenBodyMeasurements?: () => void;
  /** Compact body measurements summary ('Female · Hourglass', or '' unset). */
  bodyMeasurementsLabel?: string;
  /** Opens Account sign-in / sign-out screen. */
  onOpenAccount?: () => void;
  /** Signed-in Supabase account email (null when signed out). */
  accountEmail?: string | null;
}

/**
 * User Settings screen (Addendum A):
 * Entry point = gear icon button on post-graduation headers (Closet / Favorites / Mirror).
 * Contains:
 *   - "Avatar Upload" button launching the existing `retake_body` graduated re-capture flow
 *   - "Garment Queue" row navigating to the live Garment Queue screen
 *   - Disabled placeholder rows for future Style preferences and Appearance settings
 */
export function UserSettingsScreen({
  onBack,
  onAvatarUpload,
  onOpenGarmentQueue,
  onOpenStylePreferences,
  stylePrefsCount = 0,
  onOpenHairstyles,
  hairPrefLabel = '',
  onOpenBodyMeasurements,
  bodyMeasurementsLabel = '',
  onOpenAccount,
  accountEmail = null,
}: UserSettingsScreenProps) {
  return (
    <View style={styles.root} testID="user-settings-screen">
      {/* Header */}
      <View style={styles.header}>
        <TouchableOpacity
          testID="settings-back-btn"
          style={styles.backBtn}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel="Back to Closet"
          hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
        >
          <Image
            source={{ uri: ICON_CHEVRON_LEFT_INK }}
            style={styles.backIcon}
            contentFit="contain"
          />
        </TouchableOpacity>
        <Text style={styles.headerTitle}>Settings</Text>
        <View style={styles.headerSpacer} />
      </View>

      <ScrollView
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator={false}
      >
        {onOpenAccount && (
          <>
            <Text style={styles.sectionLabel}>ACCOUNT</Text>
            <View style={styles.cardGroup}>
              <TouchableOpacity
                testID="settings-account-row"
                style={styles.row}
                onPress={onOpenAccount}
                activeOpacity={0.8}
                accessibilityRole="button"
                accessibilityLabel={accountEmail ? `Account ${accountEmail}` : 'Sign in to Account'}
              >
                <View style={styles.rowIconTile}>
                  <Image
                    source={{ uri: ICON_BODY_INK }}
                    style={styles.rowIcon}
                    contentFit="contain"
                  />
                </View>
                <View style={styles.rowBody}>
                  <Text style={styles.rowTitle}>
                    {accountEmail ? 'Account' : 'Sign In'}
                  </Text>
                  <Text style={styles.rowSubtitle} numberOfLines={1}>
                    {accountEmail
                      ? `Signed in · ${accountEmail}`
                      : 'Sign in to unlock your private hairstyle previews'}
                  </Text>
                </View>
                <Image
                  source={{ uri: ICON_CHEVRON_RIGHT_INK }}
                  style={styles.chevronIcon}
                  contentFit="contain"
                />
              </TouchableOpacity>
            </View>
          </>
        )}

        {/* Studio & Processing */}
        <Text style={styles.sectionLabel}>STUDIO</Text>
        <View style={styles.cardGroup}>
          <TouchableOpacity
            testID="settings-avatar-upload-btn"
            style={styles.row}
            onPress={onAvatarUpload}
            activeOpacity={0.8}
            accessibilityRole="button"
            accessibilityLabel="Avatar Upload"
          >
            <View style={styles.rowIconTile}>
              <Image
                source={{ uri: ICON_BODY_INK }}
                style={styles.rowIcon}
                contentFit="contain"
              />
            </View>
            <View style={styles.rowBody}>
              <Text style={styles.rowTitle}>Avatar Upload</Text>
              <Text style={styles.rowSubtitle}>
                Retake or replace your full-body studio twin
              </Text>
            </View>
            <Image
              source={{ uri: ICON_CHEVRON_RIGHT_INK }}
              style={styles.chevronIcon}
              contentFit="contain"
            />
          </TouchableOpacity>

          <View style={styles.rowDivider} />

          <TouchableOpacity
            testID="settings-garment-queue-row"
            style={styles.row}
            onPress={onOpenGarmentQueue}
            activeOpacity={0.8}
            accessibilityRole="button"
            accessibilityLabel="Garment Queue"
          >
            <View style={styles.rowIconTile}>
              <Image
                source={{ uri: ICON_QUEUE_INK }}
                style={styles.rowIcon}
                contentFit="contain"
              />
            </View>
            <View style={styles.rowBody}>
              <Text style={styles.rowTitle}>Garment Queue</Text>
              <Text style={styles.rowSubtitle}>
                Track pose fan-out, digitization, and render jobs
              </Text>
            </View>
            <Image
              source={{ uri: ICON_CHEVRON_RIGHT_INK }}
              style={styles.chevronIcon}
              contentFit="contain"
            />
          </TouchableOpacity>
        </View>

        {/* Preferences */}
        <Text style={styles.sectionLabel}>PREFERENCES</Text>
        <View style={styles.cardGroup}>
          <TouchableOpacity
            testID="settings-style-prefs-row"
            style={[styles.row, !onOpenStylePreferences && styles.rowDisabled]}
            onPress={onOpenStylePreferences}
            disabled={!onOpenStylePreferences}
            activeOpacity={0.8}
            accessibilityRole="button"
            accessibilityState={{ disabled: !onOpenStylePreferences }}
            accessibilityLabel="Style preferences"
          >
            <View style={[styles.rowIconTile, !onOpenStylePreferences && styles.rowIconTileDisabled]}>
              <Image
                source={{ uri: ICON_SLIDERS_MUTED }}
                style={styles.rowIcon}
                contentFit="contain"
              />
            </View>
            <View style={styles.rowBody}>
              <Text style={[styles.rowTitle, !onOpenStylePreferences && styles.rowTitleDisabled]}>
                Style preferences
              </Text>
              <Text style={onOpenStylePreferences ? styles.rowSubtitle : styles.rowSubtitleDisabled}>
                {onOpenStylePreferences
                  ? `${stylePrefsCount} style${stylePrefsCount === 1 ? '' : 's'} selected · tunes outfit picks`
                  : 'Fit profile, color palette, and outfit scoring'}
              </Text>
            </View>
            {onOpenStylePreferences ? (
              <Image
                source={{ uri: ICON_CHEVRON_RIGHT_INK }}
                style={styles.chevronIcon}
                contentFit="contain"
              />
            ) : (
              <View style={styles.soonBadge}>
                <Text style={styles.soonBadgeText}>SOON</Text>
              </View>
            )}
          </TouchableOpacity>

          <View style={styles.rowDivider} />

          {/* Avatar Hair styles (Hairstyles v1.1, Decision 1/8): detail line
              shows the current hairstyle + color once set, else 'Not set'.
              The row ALWAYS opens the picker — segmentation is an apply-time
              concern; entry is never gated or disabled. */}
          <TouchableOpacity
            testID="settings-hairstyles-row"
            style={[styles.row, !onOpenHairstyles && styles.rowDisabled]}
            onPress={onOpenHairstyles}
            disabled={!onOpenHairstyles}
            activeOpacity={0.8}
            accessibilityRole="button"
            accessibilityState={{ disabled: !onOpenHairstyles }}
            accessibilityLabel="Avatar Hairstyles"
          >
            <View style={[styles.rowIconTile, !onOpenHairstyles && styles.rowIconTileDisabled]}>
              <Image
                source={{ uri: ICON_APPEARANCE_MUTED }}
                style={styles.rowIcon}
                contentFit="contain"
              />
            </View>
            <View style={styles.rowBody}>
              <Text style={[styles.rowTitle, !onOpenHairstyles && styles.rowTitleDisabled]}>
                Avatar Hair styles
              </Text>
              <Text style={styles.rowSubtitle} numberOfLines={1}>
                {hairPrefLabel || 'Not set'}
              </Text>
            </View>
            {onOpenHairstyles ? (
              <Image
                source={{ uri: ICON_CHEVRON_RIGHT_INK }}
                style={styles.chevronIcon}
                contentFit="contain"
              />
            ) : (
              <View style={styles.soonBadge}>
                <Text style={styles.soonBadgeText}>SOON</Text>
              </View>
            )}
          </TouchableOpacity>

          <View style={styles.rowDivider} />

          {/* Body measurements (Body Meas v1): same Studio row style as
              Avatar Hair styles; detail shows derived body type once set. */}
          <TouchableOpacity
            testID="settings-body-measurements-row"
            style={[styles.row, !onOpenBodyMeasurements && styles.rowDisabled]}
            onPress={onOpenBodyMeasurements}
            disabled={!onOpenBodyMeasurements}
            activeOpacity={0.8}
            accessibilityRole="button"
            accessibilityState={{ disabled: !onOpenBodyMeasurements }}
            accessibilityLabel="Body measurements"
          >
            <View
              style={[
                styles.rowIconTile,
                !onOpenBodyMeasurements && styles.rowIconTileDisabled,
              ]}
            >
              <Image
                source={{ uri: ICON_MEASURE_MUTED }}
                style={styles.rowIcon}
                contentFit="contain"
              />
            </View>
            <View style={styles.rowBody}>
              <Text
                style={[
                  styles.rowTitle,
                  !onOpenBodyMeasurements && styles.rowTitleDisabled,
                ]}
              >
                Body measurements
              </Text>
              <Text style={styles.rowSubtitle} numberOfLines={1}>
                {bodyMeasurementsLabel || 'Not set'}
              </Text>
            </View>
            {onOpenBodyMeasurements ? (
              <Image
                source={{ uri: ICON_CHEVRON_RIGHT_INK }}
                style={styles.chevronIcon}
                contentFit="contain"
              />
            ) : (
              <View style={styles.soonBadge}>
                <Text style={styles.soonBadgeText}>SOON</Text>
              </View>
            )}
          </TouchableOpacity>

          <View style={styles.rowDivider} />

          <TouchableOpacity
            testID="settings-appearance-row"
            style={[styles.row, styles.rowDisabled]}
            disabled
            accessibilityRole="button"
            accessibilityState={{ disabled: true }}
            accessibilityLabel="Appearance"
          >
            <View style={[styles.rowIconTile, styles.rowIconTileDisabled]}>
              <Image
                source={{ uri: ICON_APPEARANCE_MUTED }}
                style={styles.rowIcon}
                contentFit="contain"
              />
            </View>
            <View style={styles.rowBody}>
              <Text style={[styles.rowTitle, styles.rowTitleDisabled]}>
                Appearance
              </Text>
              <Text style={styles.rowSubtitleDisabled}>
                Studio Plaster light and Graphite dark theme
              </Text>
            </View>
            <View style={styles.soonBadge}>
              <Text style={styles.soonBadgeText}>SOON</Text>
            </View>
          </TouchableOpacity>
        </View>
      </ScrollView>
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
    fontSize: 22,
    fontWeight: '700',
    letterSpacing: -0.6,
    color: STUDIO.ink,
  },
  headerSpacer: {
    width: 38,
  },
  scrollContent: {
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.xl,
  },
  sectionLabel: {
    ...MONO_TEXT,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 1.0,
    color: STUDIO.inkMuted,
    marginTop: SPACING.md,
    marginBottom: SPACING.xs,
    marginLeft: SPACING.xxs,
  },
  cardGroup: {
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.card,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: SPACING.md,
    paddingVertical: 14,
    gap: SPACING.grid,
  },
  rowDisabled: {
    opacity: 0.62,
  },
  rowDivider: {
    height: 1,
    backgroundColor: STUDIO.borderHairline,
    marginLeft: 64,
  },
  rowIconTile: {
    width: 36,
    height: 36,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.backdropPlasterLight,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  rowIconTileDisabled: {
    backgroundColor: STUDIO.surfaceSubtle,
  },
  rowIcon: {
    width: 18,
    height: 18,
  },
  rowBody: {
    flex: 1,
    gap: 2,
  },
  rowTitle: {
    fontSize: 15.5,
    fontWeight: '600',
    letterSpacing: -0.2,
    color: STUDIO.ink,
  },
  rowTitleDisabled: {
    color: STUDIO.inkSecondary,
  },
  rowSubtitle: {
    fontSize: 12.5,
    color: STUDIO.inkSecondary,
  },
  rowSubtitleDisabled: {
    fontSize: 12.5,
    color: STUDIO.inkMuted,
  },
  chevronIcon: {
    width: 16,
    height: 16,
  },
  soonBadge: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surfaceSubtle,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  soonBadgeText: {
    ...MONO_TEXT,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.6,
    color: STUDIO.inkMuted,
  },
});
