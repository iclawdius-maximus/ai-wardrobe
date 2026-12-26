import React, { useState } from 'react';
import { View, Text, TextInput, TouchableOpacity, StyleSheet, Alert } from 'react-native';
import { supabase } from '../../lib/supabase';

export interface SignUpScreenProps {
  navigation?: { navigate: (screen: string) => void };
  onBack?: () => void;
  onSwitchToLogin?: () => void;
}

export default function SignUpScreen({
  navigation,
  onBack,
  onSwitchToLogin,
}: SignUpScreenProps) {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);

  const handleSignUp = async () => {
    setLoading(true);
    try {
      const { error } = await supabase.auth.signUp({
        email: email.trim(),
        password,
      });

      if (error) {
        Alert.alert('Sign up failed', error.message);
      } else {
        Alert.alert('Success', 'Account created successfully! Please check your email for verification.');
        if (onSwitchToLogin) {
          onSwitchToLogin();
        } else {
          navigation?.navigate('Login');
        }
      }
    } catch (error: any) {
      Alert.alert('Sign up failed', error.message);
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
      <Text style={styles.title}>Sign Up</Text>
      <TextInput
        testID="auth-email-input"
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
        style={styles.input}
        placeholder="Password"
        value={password}
        onChangeText={setPassword}
        secureTextEntry
        autoCapitalize="none"
        autoCorrect={false}
      />
      <TouchableOpacity style={styles.button} onPress={handleSignUp} disabled={loading}>
        <Text style={styles.buttonText}>{loading ? 'Signing up...' : 'Sign Up'}</Text>
      </TouchableOpacity>
      <TouchableOpacity style={styles.linkButton} onPress={handleLogin}>
        <Text style={styles.linkButtonText}>Already have an account? Login</Text>
      </TouchableOpacity>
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
    marginBottom: 20,
    textAlign: 'center',
    color: '#171717',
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