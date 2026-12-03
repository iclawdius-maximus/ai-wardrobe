// TODO:
// AUTH FLOW PARKED 2026-12-02 (J directive): login disabled, straight to staged onboarding. Re-enable by uncommenting the auth block.

import React from 'react';
import { StyleSheet, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { NavigationContainer } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { StagedFlowScreen } from './staged/StagedFlowScreen';
import { WardrobeProvider } from './staged/state/wardrobeStore';
import { STUDIO } from './staged/theme';
import AutoUpdateOverlay from '../lib/ota/AutoUpdateOverlay';

// --- PARKED AUTH IMPORTS (uncomment to re-enable login/signup flow) ---
// import LoginScreen from './auth/LoginScreen';
// import SignUpScreen from './auth/SignUpScreen';
// import { AuthProvider, useAuth } from '../lib/authContext';

const Stack = createNativeStackNavigator();

// --- PARKED AUTH STACK (uncomment to re-enable login/signup flow) ---
// function AuthStack() {
//   return (
//     <Stack.Navigator>
//       <Stack.Screen name="Login" component={LoginScreen} />
//       <Stack.Screen name="SignUp" component={SignUpScreen} />
//     </Stack.Navigator>
//   );
// }

function RootNavigator() {
  // --- PARKED AUTH GATE (uncomment to re-enable session check) ---
  // const { session, loading } = useAuth();
  // if (loading) return null;
  // if (!session) {
  //   return (
  //     <NavigationContainer>
  //       <AuthStack />
  //     </NavigationContainer>
  //   );
  // }

  return (
    <View style={styles.root}>
      <StatusBar style="dark" />
      <NavigationContainer>
        <Stack.Navigator screenOptions={{ headerShown: false }}>
          <Stack.Screen name="StagedFlow" component={StagedFlowScreen} />
        </Stack.Navigator>
      </NavigationContainer>
      <AutoUpdateOverlay />
    </View>
  );
}

export default function RootLayout() {
  return (
    <SafeAreaProvider>
      {/* --- PARKED AUTH PROVIDER (wrap WardrobeProvider in <AuthProvider> to re-enable) --- */}
      <WardrobeProvider>
        <RootNavigator />
      </WardrobeProvider>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
  },
});
