import React from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { AUTH_GATE_MARKER } from '../services/authGate';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';

export interface AuthGateOverlayProps {
  /** 'closet' renders a non-blocking banner (browsing stays open);
   *  'favorites' renders a full-area overlay covering the Favorites tab body. */
  variant: 'closet' | 'favorites';
  onSignIn: () => void;
  onCreateAccount: () => void;
}

/**
 * Auth Gate v1 — Login / Register CTA overlay for Closet & Favorites tabs.
 *
 * Uses Monolith Studio tokens exclusively (no hardcoded hex values).
 * - Closet (`variant="closet"`): non-blocking Studio card above the rack so
 *   users can continue browsing their anonymous closet while prompted to sign
 *   in before uploading a second garment or hitting the 7-day anon expiry.
 * - Favorites (`variant="favorites"`): full-content overlay gating Favorites
 *   behind sign-in/registration; dismissed automatically once signed in.
 */
export function AuthGateOverlay({
  variant,
  onSignIn,
  onCreateAccount,
}: AuthGateOverlayProps) {
  if (variant === 'closet') {
    return (
      <View
        testID="closet-auth-cta-overlay"
        style={styles.bannerCard}
        accessibilityLabel="Sign in to sync your closet"
      >
        <View style={styles.bannerHeaderRow}>
          <Text style={styles.bannerTitle}>Sign in to sync your closet</Text>
          <Text testID="auth-gate-marker" style={styles.markerText}>
            {AUTH_GATE_MARKER}
          </Text>
        </View>
        <Text style={styles.bannerSub}>
          Keep your studio twin and wardrobe past 7 days and upload unlimited pieces.
        </Text>
        <View style={styles.bannerActions}>
          <TouchableOpacity
            testID="closet-auth-signin-btn"
            style={styles.primaryPill}
            onPress={onSignIn}
            accessibilityRole="button"
            accessibilityLabel="Sign in"
          >
            <Text style={styles.primaryPillText}>Sign in</Text>
          </TouchableOpacity>
          <TouchableOpacity
            testID="closet-auth-signup-btn"
            style={styles.secondaryPill}
            onPress={onCreateAccount}
            accessibilityRole="button"
            accessibilityLabel="Create account"
          >
            <Text style={styles.secondaryPillText}>Create account</Text>
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  return (
    <View
      testID="favorites-auth-cta-overlay"
      style={styles.coverBackdrop}
      accessibilityLabel="Sign in to unlock Favorites"
    >
      <View style={styles.coverCard}>
        <Text testID="auth-gate-marker" style={styles.coverMarker}>
          {AUTH_GATE_MARKER}
        </Text>
        <Text style={styles.coverTitle}>Sign in to view Favorites</Text>
        <Text style={styles.coverSub}>
          Create an account or sign in to save looks, migrate your studio twin,
          and keep your closet synced across devices.
        </Text>
        <TouchableOpacity
          testID="favorites-auth-signin-btn"
          style={styles.coverPrimaryBtn}
          onPress={onSignIn}
          accessibilityRole="button"
          accessibilityLabel="Sign in"
        >
          <Text style={styles.coverPrimaryBtnText}>Sign in</Text>
        </TouchableOpacity>
        <TouchableOpacity
          testID="favorites-auth-signup-btn"
          style={styles.coverSecondaryBtn}
          onPress={onCreateAccount}
          accessibilityRole="button"
          accessibilityLabel="Create account"
        >
          <Text style={styles.coverSecondaryBtnText}>Create account</Text>
        </TouchableOpacity>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  bannerCard: {
    marginHorizontal: SPACING.page,
    marginBottom: SPACING.sm,
    paddingHorizontal: SPACING.md,
    paddingVertical: 12,
    borderRadius: RADIUS.card,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    gap: 6,
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 3 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
  },
  bannerHeaderRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  bannerTitle: {
    fontSize: 15,
    fontWeight: '700',
    letterSpacing: -0.25,
    color: STUDIO.ink,
    flexShrink: 1,
  },
  bannerSub: {
    fontSize: 12.5,
    lineHeight: 17,
    color: STUDIO.inkSecondary,
  },
  bannerActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginTop: 4,
  },
  primaryPill: {
    flex: 1,
    height: 38,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryPillText: {
    color: STUDIO.ctaText,
    fontSize: 13.5,
    fontWeight: '700',
  },
  secondaryPill: {
    flex: 1,
    height: 38,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surfaceSubtle,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  secondaryPillText: {
    color: STUDIO.ink,
    fontSize: 13.5,
    fontWeight: '600',
  },
  markerText: {
    ...MONO_TEXT,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.5,
    color: STUDIO.inkMuted,
  },
  coverBackdrop: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: STUDIO.glassBg,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.lg,
    zIndex: 30,
  },
  coverCard: {
    width: '100%',
    maxWidth: 340,
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.xl,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    paddingHorizontal: SPACING.lg,
    paddingVertical: SPACING.lg,
    alignItems: 'center',
    gap: 10,
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.1,
    shadowRadius: 18,
    elevation: 6,
  },
  coverMarker: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '700',
    letterSpacing: 0.8,
    color: STUDIO.inkMuted,
    textTransform: 'uppercase',
  },
  coverTitle: {
    fontSize: 20,
    fontWeight: '700',
    letterSpacing: -0.4,
    color: STUDIO.ink,
    textAlign: 'center',
  },
  coverSub: {
    fontSize: 13.5,
    lineHeight: 19,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
    marginBottom: 4,
  },
  coverPrimaryBtn: {
    width: '100%',
    height: 48,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  coverPrimaryBtnText: {
    color: STUDIO.ctaText,
    fontSize: 15.5,
    fontWeight: '700',
  },
  coverSecondaryBtn: {
    width: '100%',
    height: 46,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surfaceSubtle,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  coverSecondaryBtnText: {
    color: STUDIO.ink,
    fontSize: 15,
    fontWeight: '600',
  },
});
