import React, { createContext, useContext, useState, useEffect, ReactNode } from 'react';
import { supabase } from './supabase';
import type { Session, User } from '@supabase/supabase-js';

type AuthContextType = {
  session: Session | null;
  user: User | null;
  loading: boolean;
  signIn: (email: string, password: string) => Promise<void>;
  signUp: (email: string, password: string) => Promise<void>;
  signOut: () => Promise<void>;
};

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export const AuthProvider = ({ children }: { children: ReactNode }) => {
  const [session, setSession] = useState<Session | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const getSession = async () => {
      try {
        const res = await supabase.auth?.getSession?.();
        if (!mounted) return;
        if (res?.error) {
          console.warn('[authContext] getSession error:', res.error.message);
        }
        setSession(res?.data?.session ?? null);
      } catch (err) {
        console.warn(
          '[authContext] getSession threw:',
          String((err as Error)?.message ?? err),
        );
      } finally {
        if (mounted) setLoading(false);
      }
    };

    void getSession();

    const subResult = supabase.auth?.onAuthStateChange?.((event, nextSession) => {
      if (!mounted) return;
      setSession(nextSession);
      setLoading(false);
      if (event === 'SIGNED_IN' || event === 'SIGNED_OUT' || event === 'USER_UPDATED') {
        // Bust cached hair card signed URLs so stale/other-account entries
        // never mask or poison the newly active auth scope.
        void import('../app/staged/services/hairCardHydration')
          .then(({ clearHairCardCache }) => clearHairCardCache())
          .catch(() => {});
      }
    });

    return () => {
      mounted = false;
      subResult?.data?.subscription?.unsubscribe?.();
    };
  }, []);

  const signIn = async (email: string, password: string) => {
    const { error } = await supabase.auth.signInWithPassword({ email, password });
    if (error) throw error;
  };

  const signUp = async (email: string, password: string) => {
    const { error } = await supabase.auth.signUp({ email, password });
    if (error) throw error;
  };

  const signOut = async () => {
    const { error } = await supabase.auth.signOut();
    if (error) throw error;
  };

  return (
    <AuthContext.Provider
      value={{
        session,
        user: session?.user ?? null,
        loading,
        signIn,
        signUp,
        signOut,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};

const EMPTY_AUTH: AuthContextType = {
  session: null,
  user: null,
  loading: false,
  signIn: async (email, password) => {
    const { error } = await supabase.auth.signInWithPassword({ email, password });
    if (error) throw error;
  },
  signUp: async (email, password) => {
    const { error } = await supabase.auth.signUp({ email, password });
    if (error) throw error;
  },
  signOut: async () => {
    const { error } = await supabase.auth.signOut();
    if (error) throw error;
  },
};

/** Safe auth hook for screens that may also render standalone in unit tests. */
export const useOptionalAuth = (): AuthContextType => {
  return useContext(AuthContext) ?? EMPTY_AUTH;
};
