"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { useRouter } from "next/navigation";
import { api, ApiError } from "./api";

const TOKEN_KEY = "aethercv.token";
const EMAIL_KEY = "aethercv.email";

interface AuthContextValue {
  token: string | null;
  email: string | null;
  isReady: boolean;
  isAuthenticated: boolean;
  login: (email: string, password: string) => Promise<void>;
  signup: (email: string, password: string) => Promise<void>;
  logout: () => void;
  /** Call when any request comes back 401 — clears session and redirects once. */
  handleUnauthorized: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [token, setToken] = useState<string | null>(null);
  const [email, setEmail] = useState<string | null>(null);
  const [isReady, setIsReady] = useState(false);
  const router = useRouter();

  useEffect(() => {
    const storedToken = window.localStorage.getItem(TOKEN_KEY);
    const storedEmail = window.localStorage.getItem(EMAIL_KEY);
    setToken(storedToken);
    setEmail(storedEmail);
    setIsReady(true);
  }, []);

  const persistSession = useCallback((nextToken: string, nextEmail: string) => {
    window.localStorage.setItem(TOKEN_KEY, nextToken);
    window.localStorage.setItem(EMAIL_KEY, nextEmail);
    setToken(nextToken);
    setEmail(nextEmail);
  }, []);

  const login = useCallback(
    async (loginEmail: string, password: string) => {
      const result = await api.auth.login({ email: loginEmail, password });
      persistSession(result.access_token, loginEmail);
    },
    [persistSession]
  );

  const signup = useCallback(
    async (signupEmail: string, password: string) => {
      const result = await api.auth.signup({ email: signupEmail, password });
      persistSession(result.access_token, signupEmail);
    },
    [persistSession]
  );

  const logout = useCallback(() => {
    window.localStorage.removeItem(TOKEN_KEY);
    window.localStorage.removeItem(EMAIL_KEY);
    setToken(null);
    setEmail(null);
    router.push("/login");
  }, [router]);

  const handleUnauthorized = useCallback(() => {
    window.localStorage.removeItem(TOKEN_KEY);
    window.localStorage.removeItem(EMAIL_KEY);
    setToken(null);
    setEmail(null);
    router.push("/login?expired=1");
  }, [router]);

  const value = useMemo<AuthContextValue>(
    () => ({
      token,
      email,
      isReady,
      isAuthenticated: Boolean(token),
      login,
      signup,
      logout,
      handleUnauthorized,
    }),
    [token, email, isReady, login, signup, logout, handleUnauthorized]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used within an AuthProvider");
  return ctx;
}

/** Re-exported so screens can distinguish auth failures without importing api.ts directly. */
export { ApiError };
