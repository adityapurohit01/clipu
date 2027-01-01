"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  Check,
  CheckCircle2,
  Film,
  Loader2,
  ShieldCheck,
  UserPlus,
} from "lucide-react";
import { useAuth } from "@/lib/supabase";

export default function SignupPage() {
  const router = useRouter();
  const {
    authenticated,
    isDevBypass,
    authConfigured,
    googleAuthConfigured,
    signUpWithEmail,
    signInWithGoogle,
  } = useAuth();
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [confirmNotice, setConfirmNotice] = useState(false);

  useEffect(() => {
    if (authenticated && !isDevBypass) {
      router.replace("/dashboard");
    }
  }, [authenticated, isDevBypass, router]);

  async function handleSignup(e: React.FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    setConfirmNotice(false);
    setSubmitting(true);
    const { error, needsConfirmation } = await signUpWithEmail(email, password, fullName);
    setSubmitting(false);
    if (error) {
      setErrorMsg(error);
    } else if (needsConfirmation) {
      setConfirmNotice(true);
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
        {/* Left: Tactile Clay Signup Form */}
        <div className="clay-card p-6 sm:p-8 lg:col-span-7 flex flex-col justify-between space-y-6">
          <div className="space-y-2">
            <div className="clay-pill inline-flex px-3 py-1 font-mono text-[11px] font-semibold text-[#168457]">
              30 Free Credits Included
            </div>
            <h1 className="font-display text-3xl font-bold text-[#181715]">
              Create your Clipu Studio
            </h1>
            <p className="text-sm text-[#5E5A53]">
              Convert up to 30 minutes of long-form video free. No card required.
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
                    Skip signup locally and jump straight into the studio workspace.
                  </p>
                  <Link
                    href="/dashboard"
                    className="clay-button clay-button-rec px-4 py-2 text-xs"
                  >
                    Open Studio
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

          {confirmNotice && (
            <div className="flex items-start gap-2 rounded-2xl border border-[#168457]/30 bg-[#168457]/10 p-3.5 text-xs text-[#168457]">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                Check your inbox to verify your email, then{" "}
                <Link href="/login" className="underline font-semibold">
                  log in
                </Link>{" "}
                to claim your 30 signup credits.
              </span>
            </div>
          )}

          <div className="space-y-4">
            <button
              type="button"
              onClick={handleGoogle}
              disabled={!googleAuthConfigured}
              title={
                googleAuthConfigured
                  ? "Sign up with Google"
                  : "Google OAuth not configured yet — create your account with email & password below"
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
              Sign up with Google
            </button>

            <div className="relative flex items-center py-1">
              <div className="flex-grow border-t border-[#181715]/10" />
              <span className="mx-3 font-mono text-[10px] uppercase tracking-wider text-[#5E5A53]">
                or email
              </span>
              <div className="flex-grow border-t border-[#181715]/10" />
            </div>

            <form onSubmit={handleSignup} className="space-y-3.5">
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-[#181715]">
                  Full name
                </label>
                <input
                  type="text"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Aditya Purohit"
                  className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2.5 text-base sm:text-sm text-[#181715] outline-none focus:border-[#E54826]"
                />
              </div>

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
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="At least 6 characters"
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
                  <UserPlus className="h-4 w-4" />
                )}
                Create Free Account
              </button>
            </form>
          </div>

          <p className="text-center text-xs text-[#5E5A53]">
            Already have an account?{" "}
            <Link href="/login" className="inline-flex min-h-[44px] items-center font-semibold text-[#E54826] hover:underline">
              Log in
            </Link>
          </p>
        </div>

        {/* Right: Cinema-Slate Vertical Export Preview */}
        <div className="rounded-[24px] bg-[#171614] p-6 sm:p-8 text-[#FCFBF8] lg:col-span-5 flex flex-col justify-between border border-[#181715]/20 shadow-clay">
          <div className="flex items-center justify-between text-xs">
            <span className="font-mono uppercase tracking-wider text-[#FCFBF8]/60">
              Creator Export Kit
            </span>
            <span className="rounded-full bg-[#E54826]/25 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#FF8C73]">
              SHORTS + REELS
            </span>
          </div>

          <div className="mx-auto my-6 w-48 rounded-2xl border border-white/15 bg-[#23211E] p-3 aspect-[9/16] flex flex-col justify-between">
            <div className="flex items-center justify-between text-[10px] font-mono text-[#FCFBF8]/65">
              <span>SPLIT</span>
              <span>1:12</span>
            </div>
            <div className="space-y-2 text-center">
              <div className="rounded-lg bg-[#FCFBF8] px-2.5 py-1.5 text-[11px] font-bold text-[#181715]">
                The 3-second hook rule
              </div>
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-white/10">
                <Film className="h-5 w-5 text-[#FCFBF8]" />
              </div>
            </div>
            <div className="space-y-1 text-center">
              <p className="font-display text-xs font-extrabold text-[#FACC15]">
                HIGH RETENTION CUT
              </p>
              <p className="font-mono text-[10px] text-[#FCFBF8]/70">
                -14 LUFS • 48 kHz
              </p>
            </div>
          </div>

          <ul className="space-y-2 text-xs text-[#FCFBF8]/80">
            <li className="flex items-center gap-2">
              <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
              <span>Pay only for source minutes processed</span>
            </li>
            <li className="flex items-center gap-2">
              <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
              <span>Auto-refunded if a pipeline job fails</span>
            </li>
            <li className="flex items-center gap-2">
              <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
              <span>Interactive shot crop &amp; caption editor</span>
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
