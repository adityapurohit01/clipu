"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  Check,
  Film,
  Loader2,
  LogIn,
  ShieldCheck,
} from "lucide-react";
import { useAuth } from "@/lib/supabase";

export default function LoginPage() {
  const router = useRouter();
  const {
    authenticated,
    isDevBypass,
    authConfigured,
    googleAuthConfigured,
    signInWithEmail,
    signInWithGoogle,
  } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (authenticated && !isDevBypass) {
      router.replace("/dashboard");
    }
  }, [authenticated, isDevBypass, router]);

  async function handleEmailLogin(e: React.FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    setSubmitting(true);
    const { error } = await signInWithEmail(email, password);
    setSubmitting(false);
    if (error) {
      setErrorMsg(error);
    } else {
      router.push("/dashboard");
    }
  }

  async function handleGoogle() {
    setErrorMsg(null);
    const { error } = await signInWithGoogle();
    if (error) setErrorMsg(error);
  }

  return (
    <div className="mx-auto max-w-5xl px-4 py-10 sm:px-6">
      <div className="grid items-stretch gap-6 lg:grid-cols-12">
        {/* Left: Tactile Clay Auth Form */}
        <div className="clay-card p-6 sm:p-8 lg:col-span-7 flex flex-col justify-between space-y-6">
          <div className="space-y-2">
            <p className="font-mono text-[11px] uppercase tracking-wider text-[#E54826] font-semibold">
              Creator Studio Access
            </p>
            <h1 className="font-display text-3xl font-bold text-[#181715]">
              Welcome back to Clipu
            </h1>
            <p className="text-sm text-[#5E5A53]">
              Sign in to access your jobs, credits, and Export Kits.
            </p>
          </div>

          {isDevBypass && (
            <div className="rounded-2xl border border-[#168457]/25 bg-[#168457]/8 p-4 text-xs">
              <div className="flex items-start gap-2.5">
                <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-[#168457]" />
                <div className="space-y-2 flex-1">
                  <p className="font-semibold text-[#181715]">
                    Local Dev Auth Bypass Active
                  </p>
                  <p className="text-[#5E5A53]">
                    Authenticated automatically as the seeded local dev user (
                    <code className="font-mono">dev@clipu.local</code>).
                  </p>
                  <Link
                    href="/dashboard"
                    className="clay-button clay-button-rec min-h-[44px] px-4 py-2 text-xs"
                  >
                    Enter Studio
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                </div>
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="flex items-start gap-2 rounded-2xl border border-[#E54826]/30 bg-[#E54826]/10 p-3.5 text-xs text-[#E54826]">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{errorMsg}</span>
            </div>
          )}

          <div className="space-y-4">
            <button
              type="button"
              onClick={handleGoogle}
              disabled={!googleAuthConfigured}
              title={
                googleAuthConfigured
                  ? "Sign in with Google"
                  : "Google OAuth not configured yet — use email & password below"
              }
              className="clay-button clay-button-paper w-full py-3 text-sm"
            >
              <svg className="h-4 w-4" viewBox="0 0 24 24" aria-hidden="true">
                <path
                  fill="#4285F4"
                  d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
                />
                <path
                  fill="#34A853"
                  d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z"
                />
                <path
                  fill="#FBBC05"
                  d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z"
                />
                <path
                  fill="#EA4335"
                  d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z"
                />
              </svg>
              Continue with Google
            </button>

            <div className="relative flex items-center py-1">
              <div className="flex-grow border-t border-[#181715]/10" />
              <span className="mx-3 font-mono text-[10px] uppercase tracking-wider text-[#5E5A53]">
                or email
              </span>
              <div className="flex-grow border-t border-[#181715]/10" />
            </div>

            <form onSubmit={handleEmailLogin} className="space-y-3.5">
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-[#181715]">
                  Email address
                </label>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="you@studio.com"
                  className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2.5 text-base sm:text-sm text-[#181715] outline-none focus:border-[#E54826]"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold text-[#181715]">
                  Password
                </label>
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2.5 text-base sm:text-sm text-[#181715] outline-none focus:border-[#E54826]"
                />
              </div>

              <button
                type="submit"
                disabled={submitting || !authConfigured}
                className="clay-button clay-button-rec w-full min-h-[44px] py-3 text-sm"
              >
                {submitting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <LogIn className="h-4 w-4" />
                )}
                Sign In
              </button>
            </form>
          </div>

          <p className="text-center text-xs text-[#5E5A53]">
            New to Clipu?{" "}
            <Link href="/signup" className="inline-flex min-h-[44px] items-center font-semibold text-[#E54826] hover:underline">
              Create an account (30 free credits)
            </Link>
          </p>
        </div>

        {/* Right: Cinema-Slate Vertical Export Preview */}
        <div className="rounded-[24px] bg-[#171614] p-6 sm:p-8 text-[#FCFBF8] lg:col-span-5 flex flex-col justify-between border border-[#181715]/20 shadow-clay">
          <div className="flex items-center justify-between text-xs">
            <span className="font-mono uppercase tracking-wider text-[#FCFBF8]/60">
              9:16 Export Kit
            </span>
            <span className="rounded-full bg-[#168457]/25 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#4ADE80]">
              1080 × 1920
            </span>
          </div>

          <div className="mx-auto my-6 w-48 rounded-2xl border border-white/15 bg-[#23211E] p-3 aspect-[9/16] flex flex-col justify-between">
            <div className="flex items-center justify-between text-[10px] font-mono text-[#FCFBF8]/65">
              <span>TRACK</span>
              <span>0:54</span>
            </div>
            <div className="space-y-2 text-center">
              <div className="rounded-lg bg-[#FCFBF8] px-2.5 py-1.5 text-[11px] font-bold text-[#181715]">
                Stop forcing 45s cuts
              </div>
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-[#E54826]/20 border border-[#E54826]/40">
                <Film className="h-5 w-5 text-[#E54826]" />
              </div>
            </div>
            <div className="space-y-1 text-center">
              <p className="font-display text-xs font-extrabold text-[#FACC15]">
                WAIT FOR THE PAYOFF
              </p>
              <p className="font-devanagari text-[10px] text-[#FCFBF8]/75">
                कहानी पूरी होने दो
              </p>
            </div>
          </div>

          <ul className="space-y-2 text-xs text-[#FCFBF8]/80">
            <li className="flex items-center gap-2">
              <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
              <span>30 free credits granted on first signup</span>
            </li>
            <li className="flex items-center gap-2">
              <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
              <span>Separate text &amp; clean 9:16 thumbnails</span>
            </li>
            <li className="flex items-center gap-2">
              <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
              <span>Source-scraped Shorts &amp; Reels hashtags</span>
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
