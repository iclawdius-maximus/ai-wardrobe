import { createClient, type Session } from '@supabase/supabase-js';
import { AppState } from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';

const supabaseUrl = process.env.EXPO_PUBLIC_SUPABASE_URL || '';
const supabaseAnonKey = process.env.EXPO_PUBLIC_SUPABASE_ANON_KEY || '';

if (!supabaseUrl || !supabaseAnonKey) {
  console.error('Missing Supabase environment variables');
}

export const supabase = createClient(supabaseUrl, supabaseAnonKey, {
  auth: {
    storage: AsyncStorage,
    autoRefreshToken: true,
    persistSession: true,
    detectSessionInUrl: false,
  },
});

// Keep the Supabase JWT refreshed whenever the app returns to foreground
// (official Supabase React Native lifecycle hook). Guarded for Jest/Node.
if (typeof AppState?.addEventListener === 'function') {
  AppState.addEventListener('change', (state) => {
    if (state === 'active') {
      supabase.auth?.startAutoRefresh?.();
    } else {
      supabase.auth?.stopAutoRefresh?.();
    }
  });
}

/**
 * Wait for supabase-js to finish restoring any persisted session from
 * AsyncStorage (and refreshing an expired access token if a refresh token
 * exists). Call before authenticated storage/DB probes so requests never
 * race startup and go out anonymously.
 */
export async function waitForAuthSession(): Promise<Session | null> {
  try {
    const auth = supabase.auth;
    if (!auth?.getSession) return null;
    const { data, error } = await auth.getSession();
    if (error) {
      console.warn('[supabase] getSession error:', error.message);
      return null;
    }
    return data?.session ?? null;
  } catch (err) {
    console.warn(
      '[supabase] getSession threw:',
      String((err as Error)?.message ?? err),
    );
    return null;
  }
}
