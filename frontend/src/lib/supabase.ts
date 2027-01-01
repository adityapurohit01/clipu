"use client";

import { createClient, Session, SupabaseClient } from "@supabase/supabase-js";
import { useRouter } from "next/navigation";
import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  getAmplifyBackend,
  isAmplifyConfigured,
  syncAmplifyProfile,
} from "@/lib/amplifyBackend";
import {
  getAuthMe,
  setAuthTokenProvider,
  setOnUnauthorizedHandler,
} from "@/lib/api";
import { BillingMeResponse } from "@/types/manifest";

const SUPABASE_URL = process.env.NEXT_PUBLIC_SUPABASE_URL || "";
const SUPABASE_ANON_KEY = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || "";
const DEV_AUTH_BYPASS = process.env.NEXT_PUBLIC_DEV_AUTH_BYPASS === "true";

let _supabase: SupabaseClient | null = null;

export function getSupabaseClient(): SupabaseClient | null {
  if (!SUPABASE_URL || !SUPABASE_ANON_KEY) return null;
  if (!_supabase) {
    _supabase = createClient(SUPABASE_URL, SUPABASE_ANON_KEY, {
      auth: {
        persistSession: true,
        autoRefreshToken: true,
      },
    });
  }
  return _supabase;
}

function toCompatSession(accessToken: string, user: { id: string; email?: string | null; name?: string | null }): Session {
  return {
    access_token: accessToken,
    refresh_token: "",
    expires_in: 900,
    token_type: "bearer",
    user: {
      id: user.id,
      email: user.email || undefined,
      app_metadata: {},
      user_metadata: { full_name: user.name || "" },
      aud: "authenticated",
      created_at: "",
    },
  } as Session;
}

interface AuthContextValue {
  loading: boolean;
  authenticated: boolean;
  isDevBypass: boolean;
  supabaseConfigured: boolean;
  authConfigured: boolean;
  googleAuthConfigured: boolean;
  amplifyConfigured: boolean;
  session: Session | null;
  billing: BillingMeResponse | null;
  refreshBilling: () => Promise<void>;
  signInWithEmail: (email: string, password: string) => Promise<{ error: string | null }>;
  signUpWithEmail: (
    email: string,
    password: string,
    fullName?: string
  ) => Promise<{ error: string | null; needsConfirmation?: boolean }>;
  signInWithGoogle: () => Promise<{ error: string | null }>;
  signOut: () => Promise<void>;
}

const AMPLIFY_ENABLED = isAmplifyConfigured();
const SUPABASE_ENABLED = Boolean(SUPABASE_URL && SUPABASE_ANON_KEY);

const AuthContext = createContext<AuthContextValue>({
  loading: true,
  authenticated: false,
  isDevBypass: DEV_AUTH_BYPASS,
  supabaseConfigured: SUPABASE_ENABLED,
  authConfigured: SUPABASE_ENABLED || AMPLIFY_ENABLED,
  googleAuthConfigured: SUPABASE_ENABLED,
  amplifyConfigured: AMPLIFY_ENABLED,
  session: null,
  billing: null,
  refreshBilling: async () => {},
  signInWithEmail: async () => ({ error: "Not initialized" }),
  signUpWithEmail: async () => ({ error: "Not initialized" }),
  signInWithGoogle: async () => ({ error: "Not initialized" }),
  signOut: async () => {},
});

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const router = useRouter();
  const [loading, setLoading] = useState(true);
  const [session, setSession] = useState<Session | null>(null);
  const [billing, setBilling] = useState<BillingMeResponse | null>(null);
  const supabase = getSupabaseClient();
  const amplifyBackend = getAmplifyBackend();
  const supabaseConfigured = Boolean(supabase);
  const amplifyConfigured = Boolean(amplifyBackend);
  const authConfigured = supabaseConfigured || amplifyConfigured;
  const googleAuthConfigured = supabaseConfigured;

  const refreshBilling = useCallback(async () => {
    if (amplifyBackend && !supabase) {
      const { data } = await amplifyBackend.auth.getSession();
      const ampUser = data?.session?.user;
      if (ampUser) {
        const ampProfile = await syncAmplifyProfile({
          id: ampUser.id,
          email: ampUser.email,
          name: ampUser.name,
        });
        if (ampProfile) {
          setBilling(ampProfile);
        }
        // Overlay FastAPI billing ledger only when a remote API backend is configured
        if (process.env.NEXT_PUBLIC_API_BASE) {
          try {
            const me = await getAuthMe();
            setBilling(me);
          } catch {
            // Keep Amplify Postgres profile when Python worker API is offline
          }
        }
        return;
      }
    }

    try {
      const me = await getAuthMe();
      setBilling(me);
    } catch {
      setBilling(null);
    }
  }, [amplifyBackend, supabase]);

  useEffect(() => {
    setAuthTokenProvider(async () => {
      if (supabase) {
        const { data } = await supabase.auth.getSession();
        return data.session?.access_token ?? null;
      }
      if (amplifyBackend) {
        const { data } = await amplifyBackend.auth.getSession();
        return data?.session?.access_token ?? null;
      }
      return null;
    });

    setOnUnauthorizedHandler(() => {
      if (!DEV_AUTH_BYPASS) {
        setSession(null);
        setBilling(null);
        router.replace("/login");
      }
    });

    let mounted = true;
    async function init() {
      if (supabase) {
        const { data } = await supabase.auth.getSession();
        if (!mounted) return;
        setSession(data.session ?? null);
        if (data.session || DEV_AUTH_BYPASS) {
          await refreshBilling();
        }
      } else if (amplifyBackend) {
        const { data } = await amplifyBackend.auth.getSession();
        if (!mounted) return;
        if (data?.session) {
          setSession(toCompatSession(data.session.access_token, data.session.user));
          await refreshBilling();
        } else if (DEV_AUTH_BYPASS) {
          await refreshBilling();
        }
      } else if (DEV_AUTH_BYPASS) {
        await refreshBilling();
      }
      if (mounted) setLoading(false);
    }
    void init();

    if (!supabase && amplifyBackend) {
      const onStorage = (ev: StorageEvent) => {
        if (!mounted) return;
        if (ev.key && !ev.key.includes("backend-auth-token")) return;
        void amplifyBackend.auth.getSession().then(async ({ data }) => {
          if (!mounted) return;
          if (data?.session) {
            setSession(toCompatSession(data.session.access_token, data.session.user));
            await refreshBilling();
          } else if (!DEV_AUTH_BYPASS) {
            setSession(null);
            setBilling(null);
          }
        });
      };
      window.addEventListener("storage", onStorage);
      return () => {
        mounted = false;
        window.removeEventListener("storage", onStorage);
        setAuthTokenProvider(null);
        setOnUnauthorizedHandler(null);
      };
    }

    if (!supabase) {
      return () => {
        mounted = false;
        setAuthTokenProvider(null);
        setOnUnauthorizedHandler(null);
      };
    }

    const { data: sub } = supabase.auth.onAuthStateChange(async (_event, nextSession) => {
      setSession(nextSession);
      if (nextSession || DEV_AUTH_BYPASS) {
        await refreshBilling();
      } else {
        setBilling(null);
      }
    });

    return () => {
      mounted = false;
      sub.subscription.unsubscribe();
      setAuthTokenProvider(null);
      setOnUnauthorizedHandler(null);
    };
  }, [supabase, amplifyBackend, refreshBilling, router]);

  const signInWithEmail = useCallback(
    async (email: string, password: string) => {
      if (supabase) {
        const { error } = await supabase.auth.signInWithPassword({ email, password });
        if (error) return { error: error.message };
        await refreshBilling();
        return { error: null };
      }
      if (amplifyBackend) {
        const { data, error } = await amplifyBackend.auth.signIn.email({ email, password });
        if (error) return { error: error.message || "Sign-in failed" };
        if (data?.session) {
          setSession(toCompatSession(data.session.access_token, data.session.user));
        } else {
          const refreshed = await amplifyBackend.auth.getSession();
          if (refreshed.data?.session) {
            setSession(
              toCompatSession(refreshed.data.session.access_token, refreshed.data.session.user)
            );
          }
        }
        await refreshBilling();
        return { error: null };
      }
      return { error: "Authentication backend is not configured" };
    },
    [supabase, amplifyBackend, refreshBilling]
  );

  const signUpWithEmail = useCallback(
    async (email: string, password: string, fullName?: string) => {
      if (supabase) {
        const { data, error } = await supabase.auth.signUp({
          email,
          password,
          options: fullName ? { data: { full_name: fullName } } : undefined,
        });
        if (error) return { error: error.message };
        const needsConfirmation = !data.session;
        if (data.session) await refreshBilling();
        return { error: null, needsConfirmation };
      }
      if (amplifyBackend) {
        const { data, error } = await amplifyBackend.auth.signUp.email({
          email,
          password,
          name: (fullName || "").trim() || undefined,
        });
        if (error) return { error: error.message || "Sign-up failed" };
        const needsConfirmation = !data?.session;
        if (data?.session) {
          setSession(toCompatSession(data.session.access_token, data.session.user));
          await refreshBilling();
        }
        return { error: null, needsConfirmation };
      }
      return { error: "Authentication backend is not configured" };
    },
    [supabase, amplifyBackend, refreshBilling]
  );

  const signInWithGoogle = useCallback(async () => {
    if (!supabase) {
      return { error: "Google OAuth is not configured yet. Please sign in with email & password." };
    }
    const redirectTo =
      typeof window !== "undefined" ? `${window.location.origin}/dashboard` : undefined;
    const { error } = await supabase.auth.signInWithOAuth({
      provider: "google",
      options: { redirectTo },
    });
    return { error: error ? error.message : null };
  }, [supabase]);

  const signOut = useCallback(async () => {
    try {
      if (supabase) {
        await supabase.auth.signOut();
      } else if (amplifyBackend) {
        await amplifyBackend.auth.signOut();
      }
    } catch {
      // Clear local session state even if network sign-out fails
    } finally {
      setSession(null);
      setBilling(null);
    }
  }, [supabase, amplifyBackend]);

  const authenticated = Boolean(session) || DEV_AUTH_BYPASS;

  return React.createElement(
    AuthContext.Provider,
    {
      value: {
        loading,
        authenticated,
        isDevBypass: DEV_AUTH_BYPASS,
        supabaseConfigured,
        authConfigured,
        googleAuthConfigured,
        amplifyConfigured,
        session,
        billing,
        refreshBilling,
        signInWithEmail,
        signUpWithEmail,
        signInWithGoogle,
        signOut,
      },
    },
    children
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
