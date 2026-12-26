import React, { useState } from 'react';
import { View, Text, TextInput, TouchableOpacity, StyleSheet, Alert } from 'react-native';
import { supabase } from '../../lib/supabase';
import { AUTH_GATE_MARKER } from '../staged/services/authGate';
import { MONO_TEXT, STUDIO } from '../staged/theme';

export interface SignUpScreenProps {
  navigation?: { navigate: (screen: string) => void };
  onBack?: () => void;
  onSwitchToLogin?: () => void;
  /** Invoked when signUp returns an active session immediately (no email confirm delay). */
  onSuccess?: () => void;
  /** Invoked when signUp succeeds and requires email verification before login. */
  onSignedUp?: (email: string) => void;
  gatePrompt?: string | null;
}

export default function SignUpScreen({
  navigation,
  onBack,
  onSwitchToLogin,
  onSuccess,
  onSignedUp,
  gatePrompt = null,
}: SignUpScreenProps) {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  const handleSignUp = async () => {
    const cleanEmail = email.trim();
    if (!cleanEmail || !password) {
      setStatusError('Enter an email and password (min 6 characters).');
      return;
    }
    setLoading(true);
    setStatusError(null);
    try {
      const { data, error } = await supabase.auth.signUp({
        email: cleanEmail,
        password,
      });

      if (error) {
        setStatusError(error.message);
        Alert.alert('Sign up failed', error.message);
      } else if (data?.session) {
        onSuccess?.();
      } else {
        Alert.alert(
          'Account created',
          'Check your email to confirm your account, then sign in to migrate your avatar and closet.',
        );
        if (onSignedUp) {
          onSignedUp(cleanEmail);
        } else if (onSwitchToLogin) {
          onSwitchToLogin();
        } else {
          navigation?.navigate('Login');
        }
      }
    } catch (error: any) {
      const msg = error?.message ?? String(error);
      setStatusError(msg);
      Alert.alert('Sign up failed', msg);
    } finally {
      setLoading(false);
    }
  };

  const handleLogin = () => {
    if (onSwitchToLogin) {
      onSwitchToLogin();
    } else {
      navigation?.navigate('Login');
    }
  };

  return (
    <View style={styles.container} testID="signup-screen">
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
      <Text style={styles.title}>Create Account</Text>
      <Text style={styles.subtitle}>
        {gatePrompt ||
          'Create an account to migrate your avatar and garments and unlock unlimited uploads.'}
      </Text>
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
        testID="auth-signup-submit-btn"
        style={styles.button}
        onPress={handleSignUp}
        disabled={loading}
        accessibilityRole="button"
        accessibilityLabel="Sign Up"
      >
        <Text style={styles.buttonText}>{loading ? 'Signing up...' : 'Sign Up'}</Text>
      </TouchableOpacity>
      <TouchableOpacity
        testID="auth-switch-login-btn"
        style={styles.linkButton}
        onPress={handleLogin}
        accessibilityRole="button"
        accessibilityLabel="Already have an account? Login"
      >
        <Text style={styles.linkButtonText}>Already have an account? Login</Text>
      </TouchableOpacity>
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
  errorText: {
    color: '#B42318',
    fontSize: 13,
    textAlign: 'center',
    marginBottom: 8,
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
});