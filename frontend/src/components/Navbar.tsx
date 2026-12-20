"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useState } from "react";
import {
  Activity,
  ChevronDown,
  Coins,
  CreditCard,
  HardDrive,
  LayoutDashboard,
  Loader2,
  LogOut,
  Plus,
  RefreshCw,
  Trash2,
  User,
  X,
  Zap,
} from "lucide-react";
import { fetchSystemHealth, runSystemCleanup } from "@/lib/api";
import { useAuth } from "@/lib/supabase";
import { CleanupResult, SystemHealth } from "@/types/manifest";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 MB";
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ClipuMark({ className = "h-8 w-8" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <rect x="2" y="2" width="32" height="32" rx="10" fill="#E54826" />
      <rect
        x="10.5"
        y="7.5"
        width="15"
        height="21"
        rx="3"
        stroke="#FCFBF8"
        strokeWidth="2.2"
      />
      <path d="M15.5 14.5L21.5 18L15.5 21.5V14.5Z" fill="#FCFBF8" />
    </svg>
  );
}

export function Navbar() {
  const pathname = usePathname();
  const router = useRouter();
  const { loading, authenticated, isDevBypass, billing, signOut } = useAuth();
  const [menuOpen, setMenuOpen] = useState(false);
  const [diagOpen, setDiagOpen] = useState(false);
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [healthLoading, setHealthLoading] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [cleanupMsg, setCleanupMsg] = useState<string | null>(null);

  const credits = billing?.user?.credit_balance ?? 0;
  const planTier = (billing?.user?.plan_tier || "free").toUpperCase();
  const userEmail = billing?.user?.email || (isDevBypass ? "dev@clipu.local" : "");

  async function handleLogout() {
    setMenuOpen(false);
    await signOut();
    router.push("/login");
  }

  async function openDiagnostics() {
    setDiagOpen(true);
    setCleanupMsg(null);
    setHealthLoading(true);
    try {
      const h = await fetchSystemHealth();
      setHealth(h);
    } catch {
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  }

  async function handleCleanup() {
    setCleaning(true);
    setCleanupMsg(null);
    try {
      const res: CleanupResult = await runSystemCleanup(true);
      setCleanupMsg(
        `Freed ${formatBytes(res.freed_bytes)} (${res.deleted_files_count} files` +
          (res.skipped_locked_count > 0
            ? `, ${res.skipped_locked_count} locked skipped`
            : "") +
          ")."
      );
      const h = await fetchSystemHealth();
      setHealth(h);
    } catch (err) {
      setCleanupMsg(err instanceof Error ? err.message : "Cleanup failed");
    } finally {
      setCleaning(false);
    }
  }

  return (
    <>
      <header className="sticky top-2 sm:top-3 z-40 px-2 sm:px-6">
        <div className="glass-bar mx-auto flex max-w-6xl items-center justify-between gap-2 sm:gap-3 rounded-full px-2.5 py-2 sm:px-4">
          <div className="flex items-center gap-2 sm:gap-6 min-w-0">
            <Link href="/" className="flex items-center gap-2 pl-0.5 sm:pl-1 shrink-0">
              <ClipuMark className="h-7 w-7 sm:h-8 sm:w-8 shadow-clay-sm rounded-[10px]" />
              <span className="font-display text-base sm:text-lg font-bold tracking-tight text-[#181715]">
                {APP_NAME}
              </span>
            </Link>

            {authenticated && (
              <nav className="hidden items-center gap-1 md:flex">
                <Link
                  href="/dashboard"
                  className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-sm font-medium transition-colors ${
                    pathname?.startsWith("/dashboard") || pathname?.startsWith("/jobs")
                      ? "bg-[#181715] text-[#FCFBF8]"
                      : "text-[#5E5A53] hover:bg-[#EAE5DC]/70 hover:text-[#181715]"
                  }`}
                >
                  <LayoutDashboard className="h-3.5 w-3.5" />
                  Studio
                </Link>
                <Link
                  href="/billing"
                  className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-sm font-medium transition-colors ${
                    pathname?.startsWith("/billing")
                      ? "bg-[#181715] text-[#FCFBF8]"
                      : "text-[#5E5A53] hover:bg-[#EAE5DC]/70 hover:text-[#181715]"
                  }`}
                >
                  <CreditCard className="h-3.5 w-3.5" />
                  Billing
                </Link>
              </nav>
            )}
          </div>

          <div className="flex items-center gap-2">
            {loading ? (
              <div className="h-9 w-28 animate-pulse rounded-full bg-[#EAE5DC]" />
            ) : authenticated ? (
              <>
                <Link
                  href="/billing"
                  className="clay-pill min-h-[36px] px-2.5 py-1.5 sm:px-3 text-xs font-semibold text-[#181715] hover:bg-[#F8F5EE] shrink-0"
                  title="Available credits (1 credit = 1 minute)"
                >
                  <Zap className="h-3.5 w-3.5 text-[#168457] fill-[#168457]" />
                  <span className="font-mono tabular-nums font-bold">{credits}</span>
                  <span className="hidden sm:inline text-[#5E5A53] font-medium">Credits</span>
                </Link>

                <Link
                  href="/billing"
                  className="clay-button clay-button-rec min-h-[36px] rounded-full px-2.5 py-1.5 sm:px-3.5 text-xs font-semibold shrink-0"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span className="hidden xs:inline sm:inline">Top Up</span>
                </Link>

                {isDevBypass && (
                  <button
                    type="button"
                    onClick={openDiagnostics}
                    className="clay-pill px-2.5 py-1.5 text-xs font-medium text-[#5E5A53] hover:text-[#181715]"
                    title="Local System Health & Disk Cleanup"
                  >
                    <Activity className="h-3.5 w-3.5 text-[#D97706]" />
                    <span className="hidden lg:inline">System</span>
                  </button>
                )}

                <div className="relative">
                  <button
                    type="button"
                    onClick={() => setMenuOpen((v) => !v)}
                    className="clay-pill px-2.5 py-1.5 text-xs font-medium text-[#181715]"
                    aria-label="Account menu"
                  >
                    <User className="h-3.5 w-3.5 text-[#5E5A53]" />
                    <span className="hidden max-w-[120px] truncate sm:inline">
                      {userEmail || "Account"}
                    </span>
                    <ChevronDown className="h-3 w-3 text-[#5E5A53]" />
                  </button>

                  {menuOpen && (
                    <div
                      className="clay-card absolute right-0 mt-2.5 w-60 p-2 z-50"
                      onMouseLeave={() => setMenuOpen(false)}
                    >
                      <div className="border-b border-[#181715]/10 px-3 py-2">
                        <p className="truncate text-xs font-semibold text-[#181715]">
                          {userEmail}
                        </p>
                        <div className="mt-1 flex items-center justify-between text-[11px] text-[#5E5A53]">
                          <span>
                            Plan:{" "}
                            <strong className="font-mono text-[#181715]">{planTier}</strong>
                          </span>
                          <span className="font-mono tabular-nums text-[#168457] font-semibold">
                            {credits} cr
                          </span>
                        </div>
                      </div>
                      <div className="mt-1.5 space-y-1">
                        <Link
                          href="/dashboard"
                          onClick={() => setMenuOpen(false)}
                          className="flex items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-[#181715] hover:bg-[#EAE5DC]/60"
                        >
                          <LayoutDashboard className="h-3.5 w-3.5 text-[#5E5A53]" />
                          Creator Studio
                        </Link>
                        <Link
                          href="/billing"
                          onClick={() => setMenuOpen(false)}
                          className="flex items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-[#181715] hover:bg-[#EAE5DC]/60"
                        >
                          <Coins className="h-3.5 w-3.5 text-[#5E5A53]" />
                          Credits & Ledger
                        </Link>
                        {!isDevBypass && (
                          <button
                            type="button"
                            onClick={handleLogout}
                            className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-xs font-medium text-[#E54826] hover:bg-[#E54826]/10"
                          >
                            <LogOut className="h-3.5 w-3.5" />
                            Sign Out
                          </button>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </>
            ) : (
              <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
                <Link
                  href="/login"
                  className="clay-pill min-h-[36px] px-3 sm:px-4 py-1.5 text-xs font-semibold text-[#181715]"
                >
                  Log in
                </Link>
                <Link
                  href="/signup"
                  className="clay-button clay-button-rec min-h-[36px] rounded-full px-3 sm:px-4 py-1.5 text-xs font-semibold whitespace-nowrap"
                >
                  <span className="sm:hidden">Start Free</span>
                  <span className="hidden sm:inline">Start Free (30 Cr)</span>
                </Link>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Mobile Bottom Navigation Dock (preserves desktop header cleanly on >=768px) */}
      {authenticated && (
        <nav
          aria-label="Mobile navigation"
          className="md:hidden fixed inset-x-3 bottom-3 z-40 glass-bar rounded-full px-2 py-1.5 flex items-center justify-around gap-1"
        >
          <Link
            href="/dashboard"
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-full min-h-[40px] px-3 py-2 text-xs font-semibold transition-colors ${
              pathname?.startsWith("/dashboard") || pathname?.startsWith("/jobs")
                ? "bg-[#181715] text-[#FCFBF8]"
                : "text-[#5E5A53]"
            }`}
          >
            <LayoutDashboard className="h-3.5 w-3.5" />
            Studio
          </Link>
          <Link
            href="/billing"
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-full min-h-[40px] px-3 py-2 text-xs font-semibold transition-colors ${
              pathname?.startsWith("/billing")
                ? "bg-[#181715] text-[#FCFBF8]"
                : "text-[#5E5A53]"
            }`}
          >
            <CreditCard className="h-3.5 w-3.5" />
            Credits &amp; Billing
          </Link>
        </nav>
      )}

      {/* Dev-only System Health & Cleanup Modal */}
      {isDevBypass && diagOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#181715]/40 p-3 sm:p-4 backdrop-blur-sm">
          <div className="clay-card w-full max-w-lg max-h-[90vh] overflow-y-auto p-4 sm:p-6">
            <div className="flex items-center justify-between border-b border-[#181715]/10 pb-3">
              <div className="flex items-center gap-2">
                <HardDrive className="h-4 w-4 text-[#E54826]" />
                <h2 className="font-display text-base font-bold text-[#181715]">
                  Local Runtime & Storage
                </h2>
                <span className="rounded-full bg-[#D97706]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#D97706]">
                  DEV ONLY
                </span>
              </div>
              <button
                type="button"
                onClick={() => setDiagOpen(false)}
                className="rounded-full p-1 text-[#5E5A53] hover:bg-[#EAE5DC]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {healthLoading ? (
              <div className="flex items-center justify-center py-10 text-sm text-[#5E5A53]">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Checking local runtime…
              </div>
            ) : health ? (
              <div className="mt-4 space-y-4 text-xs">
                <div className="grid grid-cols-2 gap-2.5">
                  <div className="clay-well p-3">
                    <p className="text-[11px] text-[#5E5A53]">yt-dlp</p>
                    <p className="mt-0.5 font-mono font-semibold text-[#181715]">
                      {health.yt_dlp_version || "Not found"}
                    </p>
                  </div>
                  <div className="clay-well p-3">
                    <p className="text-[11px] text-[#5E5A53]">JS Runtime</p>
                    <p className="mt-0.5 font-mono font-semibold text-[#181715]">
                      {health.js_runtime.name
                        ? `${health.js_runtime.name} ${health.js_runtime.version || ""}`
                        : "Missing"}
                    </p>
                  </div>
                  <div className="clay-well p-3">
                    <p className="text-[11px] text-[#5E5A53]">FFmpeg / libass</p>
                    <p className="mt-0.5 font-mono font-semibold text-[#181715]">
                      {health.ffmpeg_ok ? "OK" : "Missing"}{" "}
                      {health.h264_amf_available ? "(AMF)" : "(x264)"}
                    </p>
                  </div>
                  <div className="clay-well p-3">
                    <p className="text-[11px] text-[#5E5A53]">Parallelism</p>
                    <p className="mt-0.5 font-mono font-semibold text-[#181715]">
                      {health.hardware?.parallelism?.clip_render_workers ?? 1} worker(s)
                    </p>
                  </div>
                </div>

                <div className="clay-well flex items-center justify-between p-3.5">
                  <div>
                    <p className="font-semibold text-[#181715]">
                      Free Disk: {health.storage.free_disk_gb} GB
                    </p>
                    <p className="mt-0.5 font-mono text-[11px] text-[#5E5A53]">
                      Raw cache: {formatBytes(health.storage.raw_cache_bytes)} • Outputs:{" "}
                      {formatBytes(health.storage.rendered_outputs_bytes)}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={handleCleanup}
                    disabled={cleaning}
                    className="clay-button clay-button-paper px-3 py-2 text-xs"
                  >
                    {cleaning ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Trash2 className="h-3.5 w-3.5 text-[#E54826]" />
                    )}
                    Clean Raw Cache
                  </button>
                </div>

                {cleanupMsg && (
                  <p className="rounded-xl bg-[#168457]/10 px-3 py-2 font-medium text-[#168457]">
                    {cleanupMsg}
                  </p>
                )}

                <div className="flex justify-end">
                  <button
                    type="button"
                    onClick={openDiagnostics}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-[#5E5A53] hover:text-[#181715]"
                  >
                    <RefreshCw className="h-3 w-3" /> Refresh
                  </button>
                </div>
              </div>
            ) : (
              <p className="py-6 text-center text-xs text-[#E54826]">
                Could not reach backend `/api/system/health`.
              </p>
            )}
          </div>
        </div>
      )}
    </>
  );
}

export default Navbar;
