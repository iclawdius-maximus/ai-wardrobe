import React, { useEffect, useState } from 'react';
import { NavigationContainer } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { Text, View, TouchableOpacity, StyleSheet } from 'react-native';
import * as Updates from 'expo-updates';
import LoginScreen from './app/auth/LoginScreen';
import SignUpScreen from './app/auth/SignUpScreen';
import WardrobeScreen from './app/tabs/WardrobeScreen';
import OutfitBuilderScreen from './app/tabs/OutfitBuilderScreen';
import ProfileScreen from './app/tabs/ProfileScreen';
import GarmentUploadScreen from './app/wardrobe/GarmentUploadScreen';
import GarmentDetailScreen from './app/wardrobe/GarmentDetailScreen';
import BodyScanScreen from './app/onboarding/BodyScanScreen';
import ScanProgressScreen from './app/onboarding/ScanProgressScreen';
import RenderResultScreen from './app/outfit/RenderResultScreen';
import GateDashboardScreen from './app/dev/GateDashboardScreen';
import { AuthProvider, useAuth } from './lib/authContext';
import { supabase } from './lib/supabase';
import { LoRAService } from './lib/rendering/LoRAService';
import { RenderPipeline } from './lib/rendering/RenderPipeline';

const Tab = createBottomTabNavigator();

function TabIcon({ emoji }: { emoji: string }) {
  return <Text style={{ fontSize: 20 }}>{emoji}</Text>;
}

function TabNavigator() {
  return (
    <Tab.Navigator>
      <Tab.Screen 
        name="Wardrobe" 
        component={WardrobeScreen} 
        options={{ 
          tabBarLabel: 'Wardrobe',
          tabBarIcon: () => <TabIcon emoji="👕" />
        }} 
      />
      <Tab.Screen 
        name="Outfits" 
        component={OutfitBuilderScreen} 
        options={{ 
          tabBarLabel: 'Outfits',
          tabBarIcon: () => <TabIcon emoji="✨" />
        }} 
      />
      <Tab.Screen 
        name="Profile" 
        component={ProfileScreen} 
        options={{ 
          tabBarLabel: 'Profile',
          tabBarIcon: () => <TabIcon emoji="👤" />
        }} 
      />
    </Tab.Navigator>
  );
}

const Stack = createNativeStackNavigator();

/**
 * OTA status banner — visible message when the app checks for, receives,
 * and installs an OTA update. Tap "restart" to apply.
 */
function OTAStatusBanner() {
  const [status, setStatus] = useState<
    'checking' | 'downloading' | 'ready' | 'uptodate' | 'error' | 'dev'
  >('checking');
  const [detail, setDetail] = useState<string>('');

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        if (__DEV__) {
          setStatus('dev');
          return;
        }
        const check = await Updates.checkForUpdateAsync();
        if (!check.isAvailable) {
          if (mounted) {
            setStatus('uptodate');
            setDetail(
              Updates.updateId
                ? `bundle ${Updates.updateId.substring(0, 8)}`
                : 'embedded bundle'
            );
          }
          return;
        }
        if (mounted) setStatus('downloading');
        await Updates.fetchUpdateAsync();
        if (mounted) {
          setStatus('ready');
          setDetail(
            Updates.updateId
              ? `bundle ${Updates.updateId.substring(0, 8)}`
              : 'new bundle'
          );
        }
      } catch (e) {
        if (mounted) {
          setStatus('error');
          setDetail(e instanceof Error ? e.message : String(e));
        }
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  if (status === 'dev') {
    return (
      <View style={styles.otaBanner}>
        <Text style={styles.otaText}>🛠 Dev build — OTA disabled</Text>
      </View>
    );
  }
  if (status === 'checking') {
    return (
      <View style={styles.otaBanner}>
        <Text style={styles.otaText}>📡 Checking for updates…</Text>
      </View>
    );
  }
  if (status === 'downloading') {
    return (
      <View style={[styles.otaBanner, { backgroundColor: '#e3f0ff' }]}>
        <Text style={styles.otaText}>⬇️ Downloading OTA update…</Text>
      </View>
    );
  }
  if (status === 'ready') {
    return (
      <TouchableOpacity
        style={[styles.otaBanner, { backgroundColor: '#e6ffe6' }]}
        onPress={() => {
          Updates.reloadAsync().catch(console.warn);
        }}
      >
        <Text style={styles.otaText}>
          ✅ Update installed ({detail}) — tap to restart
        </Text>
      </TouchableOpacity>
    );
  }
  if (status === 'error') {
    return (
      <View style={[styles.otaBanner, { backgroundColor: '#ffe6e6' }]}>
        <Text style={styles.otaText} numberOfLines={2}>
          ⚠️ OTA check failed: {detail}
        </Text>
      </View>
    );
  }
  return (
    <View style={styles.otaBanner}>
      <Text style={styles.otaText}>✔ Up to date ({detail})</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  otaBanner: {
    paddingHorizontal: 16,
    paddingVertical: 8,
    backgroundColor: '#f2f2f2',
  },
  otaText: {
    fontSize: 12,
    color: '#555',
  },
});

function AuthStack() {
  return (
    <Stack.Navigator>
      <Stack.Screen name="Login" component={LoginScreen} />
      <Stack.Screen name="SignUp" component={SignUpScreen} />
    </Stack.Navigator>
  );
}

function MainStack() {
  return (
    <Stack.Navigator>
      <Stack.Screen name="MainTabs" component={TabNavigator} options={{ headerShown: false }} />
    </Stack.Navigator>
  );
}

function RootNavigator() {
  const { session, loading } = useAuth();
  const [initialRoute, setInitialRoute] = useState<string | null>(null);
  const [routeLoading, setRouteLoading] = useState(true);
  const [loraLoading, setLoraLoading] = useState(false);

  useEffect(() => {
    if (loading) return;

    const determineInitialRoute = async () => {
      if (session) {
        try {
          // Pre-download LoRA weights in background
          setLoraLoading(true);
          const loraService = new LoRAService();
          try {
            await loraService.loadUserLoRA(session.user.id);
            console.log('LoRA weights pre-downloaded successfully');
          } catch (error) {
            console.warn('Failed to pre-download LoRA weights:', error);
          } finally {
            setLoraLoading(false);
          }

          // Warm up render pipeline in background
          const renderPipeline = new RenderPipeline();
          try {
            await renderPipeline.warmUp();
            console.log('Render pipeline warmed up successfully');
          } catch (error) {
            console.warn('Failed to warm up render pipeline:', error);
          }

          // Check user's body scan status — only auto-navigate if never started
          const { data, error } = await supabase
            .from('profiles')
            .select('body_scan_status')
            .eq('id', session.user.id)
            .single();

          if (error) {
            console.error('Error fetching profile:', error);
            setInitialRoute('MainTabs');
          } else if (data.body_scan_status === 'not_started') {
            // Only redirect to BodyScan on very first launch
            setInitialRoute('MainTabs');
          } else if (data.body_scan_status === 'uploaded' || data.body_scan_status === 'processing') {
            setInitialRoute('ScanProgress');
          } else {
            setInitialRoute('MainTabs');
          }
        } catch (error) {
          console.error('Error determining initial route:', error);
          setInitialRoute('MainTabs');
        }
      } else {
        setInitialRoute(null);
      }
      setRouteLoading(false);
    };

    determineInitialRoute();
  }, [session, loading]);

  if (loading || routeLoading) {
    return null;
  }

  return (
    <View style={{ flex: 1 }}>
      <OTAStatusBanner />
      <NavigationContainer>
        {session ? (
          <Stack.Navigator initialRouteName={initialRoute || 'MainTabs'}>
            <Stack.Screen
              name="MainTabs"
              component={TabNavigator}
              options={{ headerShown: false }}
            />
            <Stack.Screen name="GarmentUpload" component={GarmentUploadScreen} />
            <Stack.Screen name="GarmentDetail" component={GarmentDetailScreen} />
            <Stack.Screen name="BodyScan" component={BodyScanScreen} />
            <Stack.Screen name="ScanProgress" component={ScanProgressScreen} />
            <Stack.Screen name="RenderResult" component={RenderResultScreen} />
            <Stack.Screen
              name="GateDashboard"
              component={GateDashboardScreen}
              options={{ title: 'Spike Gate Dashboard (Dev)' }}
            />
          </Stack.Navigator>
        ) : (
          <AuthStack />
        )}
      </NavigationContainer>
    </View>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <RootNavigator />
    </AuthProvider>
  );
}
