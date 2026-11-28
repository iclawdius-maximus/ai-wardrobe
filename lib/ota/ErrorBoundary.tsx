import React from 'react';
import { ScrollView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';

interface Props {
  children: React.ReactNode;
  label?: string;
  onReset?: () => void;
}

interface State {
  hasError: boolean;
  message: string;
}

/**
 * Crash containment boundary (2026-11-27 directive):
 * uncaught render errors in a screen crash the whole app in release builds.
 * This boundary turns them into an in-app error card with a Retry, so a
 * broken viewer can never take the dashboard (or the app) down.
 */
export default class ErrorBoundary extends React.Component<Props, State> {
  state: State = { hasError: false, message: '' };

  static getDerivedStateFromError(err: Error): State {
    return { hasError: true, message: err?.message || String(err) };
  }

  componentDidCatch(err: Error) {
    console.warn('[ErrorBoundary]', this.props.label ?? 'screen', err?.message);
  }

  reset = () => {
    this.props.onReset?.();
    this.setState({ hasError: false, message: '' });
  };

  render() {
    if (this.state.hasError) {
      return (
        <View style={styles.wrap}>
          <Text style={styles.icon}>⚠️</Text>
          <Text style={styles.title}>
            {this.props.label ?? 'This section'} hit an error
          </Text>
          <Text style={styles.msg} numberOfLines={4}>
            {this.state.message}
          </Text>
          <TouchableOpacity style={styles.btn} onPress={this.reset}>
            <Text style={styles.btnText}>Try again</Text>
          </TouchableOpacity>
        </View>
      );
    }
    return this.props.children;
  }
}

const styles = StyleSheet.create({
  wrap: {
    padding: 20,
    borderRadius: 12,
    backgroundColor: '#FEF2F2',
    borderWidth: 1,
    borderColor: '#FECACA',
    alignItems: 'center',
    marginVertical: 8,
  },
  icon: { fontSize: 28, marginBottom: 6 },
  title: { fontSize: 15, fontWeight: '600', color: '#991B1B' },
  msg: { marginTop: 6, fontSize: 12, color: '#B91C1C', textAlign: 'center' },
  btn: {
    marginTop: 12,
    backgroundColor: '#991B1B',
    paddingHorizontal: 20,
    paddingVertical: 8,
    borderRadius: 8,
  },
  btnText: { color: 'white', fontSize: 13, fontWeight: '600' },
});
