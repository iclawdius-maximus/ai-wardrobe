import React, { useEffect, useState } from 'react';
import { View, Text, TextInput, TouchableOpacity, StyleSheet, Alert } from 'react-native';
import { supabase } from '../../lib/supabase';
import { useOptionalAuth } from '../../lib/authContext';
import { AUTH_GATE_MARKER } from '../staged/services/authGate';
import { MONO_TEXT, RADIUS, STUDIO } from '../staged/theme';

export interface LoginScreenProps {
  navigation?: { navigate: (screen: string) => void };
  onBack?: () => void;
  onSuccess?: () => void;
  onSwitchToSignUp?: () => void;
  /** Optional prefilled email (e.g. right after registration). */
  initialEmail?: string;
  /** Optional contextual prompt when opened via an auth gate. */
  gatePrompt?: string | null;
  /** Optional status banner (e.g. post-signup email confirmation notice). */
  noticeMessage?: string | null;
}

export default function LoginScreen({
  navigation,
  onBack,
  onSuccess,
  onSwitchToSignUp,
  initialEmail = '',
  gatePrompt = null,
  noticeMessage = null,
}: LoginScreenProps) {
  const { user, signOut } = useOptionalAuth();
  const [email, setEmail] = useState(initialEmail);
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  useEffect(() => {
    if (initialEmail && !email) {
      setEmail(initialEmail);
    }
  }, [initialEmail, email]);

  const handleLogin = async () => {
    const cleanEmail = email.trim();
    if (!cleanEmail || !password) {
      setStatusError('Enter your email and password.');
      return;
    }
    setLoading(true);
    setStatusError(null);
    try {
      const { error } = await supabase.auth.signInWithPassword({
        email: cleanEmail,
        password,
      });

      if (error) {
        setStatusError(error.message);
        Alert.alert('Login failed', error.message);
      } else {
        onSuccess?.();
      }
    } catch (error: any) {
      const msg = error?.message ?? String(error);
      setStatusError(msg);
      Alert.alert('Login failed', msg);
    } finally {
      setLoading(false);
    }
  };

  const handleSignOut = async () => {
    setLoading(true);
    setStatusError(null);
    try {
      await signOut();
    } catch (error: any) {
      setStatusError(error?.message ?? String(error));
    } finally {
      setLoading(false);
    }
  };

  const handleSignUp = () => {
    if (onSwitchToSignUp) {
      onSwitchToSignUp();
    } else {
      navigation?.navigate('SignUp');
    }
  };

  return (
    <View style={styles.container} testID="login-screen">
      {onBack && (
        <TouchableOpacity
          testID="auth-back-btn"
          style={styles.backBtn}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel="Back"
        >
          <Text style={styles.backBtnText}>← Back</Text>
        </TouchableOpacity>
      )}
      <Text style={styles.title}>{user ? 'Account' : 'Sign In'}</Text>

      {user ? (
        <View style={styles.signedInBox} testID="auth-signed-in-box">
          <Text style={styles.signedInLabel}>SIGNED IN AS</Text>
          <Text style={styles.signedInEmail} testID="auth-signed-in-email">
            {user.email ?? user.id}
          </Text>
          {statusError && <Text style={styles.errorText}>{statusError}</Text>}
          <TouchableOpacity
            testID="auth-signout-btn"
            style={[styles.button, styles.signOutBtn]}
            onPress={handleSignOut}
            disabled={loading}
            accessibilityRole="button"
            accessibilityLabel="Sign Out"
          >
            <Text style={styles.buttonText}>{loading ? 'Signing out...' : 'Sign Out'}</Text>
          </TouchableOpacity>
        </View>
      ) : (
        <>
          <Text style={styles.subtitle} testID="auth-gate-subtitle">
            {gatePrompt ||
              'Sign in with your account to sync your closet and access private previews.'}
          </Text>
          {noticeMessage ? (
            <View style={styles.noticeBox} testID="auth-notice-box">
              <Text style={styles.noticeText}>{noticeMessage}</Text>
            </View>
          ) : null}
          <TextInput
            testID="auth-email-input"
            accessibilityLabel="Email"
            style={styles.input}
            placeholder="Email"
            value={email}
            onChangeText={setEmail}
            keyboardType="email-address"
            autoCapitalize="none"
            autoCorrect={false}
          />
          <TextInput
            testID="auth-password-input"
            accessibilityLabel="Password"
            style={styles.input}
            placeholder="Password"
            value={password}
            onChangeText={setPassword}
            secureTextEntry
            autoCapitalize="none"
            autoCorrect={false}
          />
          {statusError && (
            <Text style={styles.errorText} testID="auth-error-text">
              {statusError}
            </Text>
          )}
          <TouchableOpacity
            testID="auth-submit-btn"
            style={styles.button}
            onPress={handleLogin}
            disabled={loading}
            accessibilityRole="button"
            accessibilityLabel="Login"
          >
            <Text style={styles.buttonText}>{loading ? 'Logging in...' : 'Login'}</Text>
          </TouchableOpacity>
          <TouchableOpacity
            testID="auth-switch-signup-btn"
            style={styles.linkButton}
            onPress={handleSignUp}
            accessibilityRole="button"
            accessibilityLabel="Sign Up"
          >
            <Text style={styles.linkButtonText}>Don't have an account? Sign Up</Text>
          </TouchableOpacity>
        </>
      )}
      <Text testID="auth-gate-marker" style={styles.markerText}>
        {AUTH_GATE_MARKER}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    justifyContent: 'center',
    padding: 24,
    backgroundColor: '#F6F5F1',
  },
  backBtn: {
    position: 'absolute',
    top: 60,
    left: 20,
    paddingVertical: 8,
    paddingHorizontal: 12,
  },
  backBtnText: {
    fontSize: 16,
    fontWeight: '600',
    color: '#171717',
  },
  title: {
    fontSize: 26,
    fontWeight: '700',
    marginBottom: 8,
    textAlign: 'center',
    color: '#171717',
  },
  subtitle: {
    fontSize: 13.5,
    color: '#5A5853',
    textAlign: 'center',
    marginBottom: 20,
  },
  input: {
    borderWidth: 1,
    borderColor: '#D6D3CB',
    backgroundColor: '#FFFFFF',
    padding: 12,
    marginBottom: 12,
    borderRadius: 10,
    fontSize: 15,
    color: '#171717',
  },
  button: {
    backgroundColor: '#171717',
    padding: 15,
    borderRadius: 999,
    alignItems: 'center',
    marginTop: 10,
  },
  signOutBtn: {
    backgroundColor: '#B42318',
    marginTop: 20,
  },
  buttonText: {
    color: 'white',
    fontWeight: '700',
    fontSize: 15,
  },
  linkButton: {
    marginTop: 16,
    alignItems: 'center',
  },
  linkButtonText: {
    color: '#171717',
    fontWeight: '600',
  },
  errorText: {
    color: '#B42318',
    fontSize: 13,
    textAlign: 'center',
    marginBottom: 8,
  },
  signedInBox: {
    alignItems: 'center',
    paddingTop: 12,
  },
  signedInLabel: {
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 1,
    color: '#7A7770',
    marginBottom: 4,
  },
  signedInEmail: {
    fontSize: 17,
    fontWeight: '600',
    color: '#171717',
  },
  noticeBox: {
    backgroundColor: STUDIO.successBg,
    borderWidth: 1,
    borderColor: STUDIO.successBorder,
    borderRadius: RADIUS.sm,
    paddingHorizontal: 12,
    paddingVertical: 10,
    marginBottom: 12,
  },
  noticeText: {
    color: STUDIO.success,
    fontSize: 13,
    textAlign: 'center',
    fontWeight: '600',
  },
  markerText: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '700',
    letterSpacing: 0.7,
    color: STUDIO.inkMuted,
    textAlign: 'center',
    marginTop: 24,
  },
});