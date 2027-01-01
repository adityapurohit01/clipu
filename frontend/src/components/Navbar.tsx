"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Bookmark,
  ChevronDown,
  Coins,
  CreditCard,
  HardDrive,
  LayoutDashboard,
  Loader2,
  LogOut,
  Menu,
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

import { HERO_MASCOT_SRC } from "@/lib/mascots";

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
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [diagOpen, setDiagOpen] = useState(false);
  const menuContainerRef = useRef<HTMLDivElement | null>(null);
  const isJobStudioRoute = Boolean(pathname && /^\/jobs\/[^/]+$/.test(pathname));

  useEffect(() => {
    if (!menuOpen) return;
    function onDocMouseDown(e: MouseEvent) {
      if (menuContainerRef.current && !menuContainerRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", onDocMouseDown);
    return () => document.removeEventListener("mousedown", onDocMouseDown);
  }, [menuOpen]);
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [healthLoading, setHealthLoading] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [cleanupMsg, setCleanupMsg] = useState<string | null>(null);

  const credits = billing?.user?.credit_balance ?? 0;
  const planTier = (billing?.user?.plan_tier || "free").toUpperCase();
  const userEmail = billing?.user?.email || (isDevBypass ? "dev@clipu.local" : "");

  async function handleLogout() {
    setMenuOpen(false);
    setMobileNavOpen(false);
    await signOut();
    router.replace("/login");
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
            <Link
              href={authenticated ? "/dashboard" : "/"}
              className="flex min-h-[44px] items-center gap-2 pl-0.5 sm:pl-1 shrink-0"
            >
              <img
                src={HERO_MASCOT_SRC}
                alt={`${APP_NAME} mascot`}
                className="h-8 w-8 sm:h-9 sm:w-9 rounded-[10px] object-contain drop-shadow-sm transition-transform hover:scale-105"
              />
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
                  href="/brand-kit"
                  className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-sm font-medium transition-colors ${
                    pathname?.startsWith("/brand-kit")
                      ? "bg-[#181715] text-[#FCFBF8]"
                      : "text-[#5E5A53] hover:bg-[#EAE5DC]/70 hover:text-[#181715]"
                  }`}
                >
                  <Bookmark className="h-3.5 w-3.5" />
                  Brand Kit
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

          <div className="flex items-center gap-1.5 sm:gap-2">
            {loading ? (
              <div className="h-11 w-28 animate-pulse rounded-full bg-[#EAE5DC]" />
            ) : authenticated ? (
              <>
                <Link
                  href="/billing"
                  className="clay-pill min-h-[44px] min-w-[44px] justify-center px-3 py-1.5 text-xs font-semibold text-[#181715] hover:bg-[#F8F5EE] shrink-0"
                  title="Available credits (1 credit = 1 minute)"
                >
                  <Zap className="h-3.5 w-3.5 text-[#168457] fill-[#168457]" />
                  <span className="font-mono tabular-nums font-bold">{credits}</span>
                  <span className="hidden sm:inline text-[#5E5A53] font-medium">Credits</span>
                </Link>

                <Link
                  href="/billing"
                  className="clay-button clay-button-rec min-h-[44px] min-w-[44px] rounded-full px-3 sm:px-3.5 py-1.5 text-xs font-semibold shrink-0"
                  aria-label="Top up credits"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Top Up</span>
                </Link>

                {isDevBypass && (
                  <button
                    type="button"
                    onClick={openDiagnostics}
                    className="hidden sm:inline-flex clay-pill min-h-[44px] min-w-[44px] justify-center px-2.5 py-1.5 text-xs font-medium text-[#5E5A53] hover:text-[#181715]"
                    title="Local System Health & Disk Cleanup"
                  >
                    <Activity className="h-3.5 w-3.5 text-[#D97706]" />
                    <span className="hidden lg:inline">System</span>
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => setMobileNavOpen(true)}
                  className="md:hidden clay-pill min-h-[44px] min-w-[44px] justify-center text-[#181715]"
                  aria-label="Open navigation menu"
                >
                  <Menu className="h-4 w-4" />
                </button>

                <div className="relative hidden md:block" ref={menuContainerRef}>
                  <button
                    type="button"
                    onClick={() => setMenuOpen((v) => !v)}
                    className="clay-pill min-h-[44px] px-2.5 py-1.5 text-xs font-medium text-[#181715]"
                    aria-label="Account menu"
                    aria-expanded={menuOpen}
                  >
                    <User className="h-3.5 w-3.5 text-[#5E5A53]" />
                    <span className="hidden max-w-[120px] truncate sm:inline">
                      {userEmail || "Account"}
                    </span>
                    <ChevronDown className="h-3 w-3 text-[#5E5A53]" />
                  </button>

                  {menuOpen && (
                    <div className="clay-card absolute right-0 mt-2.5 w-60 p-2 z-50">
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
                          className="flex min-h-[44px] items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-[#181715] hover:bg-[#EAE5DC]/60"
                        >
                          <LayoutDashboard className="h-3.5 w-3.5 text-[#5E5A53]" />
                          Creator Studio
                        </Link>
                        <Link
                          href="/brand-kit"
                          onClick={() => setMenuOpen(false)}
                          className="flex min-h-[44px] items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-[#181715] hover:bg-[#EAE5DC]/60"
                        >
                          <Bookmark className="h-3.5 w-3.5 text-[#5E5A53]" />
                          Brand Kit &amp; Fonts
                        </Link>
                        <Link
                          href="/billing"
                          onClick={() => setMenuOpen(false)}
                          className="flex min-h-[44px] items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-[#181715] hover:bg-[#EAE5DC]/60"
                        >
                          <Coins className="h-3.5 w-3.5 text-[#5E5A53]" />
                          Credits &amp; Ledger
                        </Link>
                        {!isDevBypass && (
                          <button
                            type="button"
                            onClick={handleLogout}
                            className="flex min-h-[44px] w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-xs font-medium text-[#E54826] hover:bg-[#E54826]/10"
                          >
                            <LogOut className="h-3.5 w-3.5" />
                            Log Out
                          </button>
                        )}
                      </div>
                    </div>
                  )}
                </div>

                {!isDevBypass && (
                  <button
                    type="button"
                    onClick={handleLogout}
                    className="hidden md:inline-flex clay-pill min-h-[44px] items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-[#E54826] hover:bg-[#E54826]/10 shrink-0"
                    title="Log out of Clipu"
                  >
                    <LogOut className="h-3.5 w-3.5" />
                    <span className="hidden lg:inline">Log out</span>
                  </button>
                )}
              </>
            ) : (
              <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
                <Link
                  href="/login"
                  className="clay-pill min-h-[44px] px-3 sm:px-4 py-1.5 text-xs font-semibold text-[#181715]"
                >
                  Log in
                </Link>
                <Link
                  href="/signup"
                  className="clay-button clay-button-rec min-h-[44px] rounded-full px-3 sm:px-4 py-1.5 text-xs font-semibold whitespace-nowrap"
                >
                  <span className="sm:hidden">Start Free</span>
                  <span className="hidden sm:inline">Start Free (30 Cr)</span>
                </Link>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Mobile Slide-Over Menu */}
      {authenticated && mobileNavOpen && (
        <div className="md:hidden fixed inset-0 z-50 flex justify-end bg-[#181715]/45 backdrop-blur-sm">
          <div className="clay-card h-full w-72 max-w-[85vw] rounded-none rounded-l-[24px] p-5 flex flex-col justify-between">
            <div className="space-y-5">
              <div className="flex items-center justify-between border-b border-[#181715]/10 pb-3">
                <div>
                  <p className="font-display text-sm font-bold text-[#181715]">{APP_NAME} Menu</p>
                  <p className="font-mono text-[11px] text-[#5E5A53] truncate max-w-[180px]">
                    {userEmail}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setMobileNavOpen(false)}
                  className="clay-pill min-h-[44px] min-w-[44px] justify-center text-[#181715]"
                  aria-label="Close navigation menu"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <nav className="space-y-1.5" aria-label="Slide-over navigation">
                <Link
                  href="/dashboard"
                  onClick={() => setMobileNavOpen(false)}
                  className={`flex min-h-[44px] items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm font-semibold ${
                    pathname?.startsWith("/dashboard")
                      ? "bg-[#181715] text-[#FCFBF8]"
                      : "text-[#181715] hover:bg-[#EAE5DC]/60"
                  }`}
                >
                  <LayoutDashboard className="h-4 w-4" />
                  Dashboard
                </Link>
                <Link
                  href="/brand-kit"
                  onClick={() => setMobileNavOpen(false)}
                  className={`flex min-h-[44px] items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm font-semibold ${
                    pathname?.startsWith("/brand-kit")
                      ? "bg-[#181715] text-[#FCFBF8]"
                      : "text-[#181715] hover:bg-[#EAE5DC]/60"
                  }`}
                >
                  <Bookmark className="h-4 w-4" />
                  Brand Kit
                </Link>
                <Link
                  href="/billing"
                  onClick={() => setMobileNavOpen(false)}
                  className={`flex min-h-[44px] items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm font-semibold ${
                    pathname?.startsWith("/billing")
                      ? "bg-[#181715] text-[#FCFBF8]"
                      : "text-[#181715] hover:bg-[#EAE5DC]/60"
                  }`}
                >
                  <CreditCard className="h-4 w-4" />
                  Billing ({credits} cr)
                </Link>
                {isDevBypass && (
                  <button
                    type="button"
                    onClick={() => {
                      setMobileNavOpen(false);
                      void openDiagnostics();
                    }}
                    className="flex min-h-[44px] w-full items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-left text-sm font-semibold text-[#181715] hover:bg-[#EAE5DC]/60"
                  >
                    <Activity className="h-4 w-4 text-[#D97706]" />
                    System Health
                  </button>
                )}
              </nav>
            </div>

            <div className="space-y-2 border-t border-[#181715]/10 pt-3">
              <div className="flex items-center justify-between text-xs text-[#5E5A53]">
                <span>Plan Tier</span>
                <span className="font-mono font-bold uppercase text-[#181715]">{planTier}</span>
              </div>
              {!isDevBypass && (
                <button
                  type="button"
                  onClick={() => {
                    setMobileNavOpen(false);
                    void handleLogout();
                  }}
                  className="flex min-h-[44px] w-full items-center gap-2 rounded-xl px-3.5 py-2 text-left text-xs font-semibold text-[#E54826] hover:bg-[#E54826]/10"
                >
                  <LogOut className="h-4 w-4" />
                  Sign Out
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Mobile Bottom Navigation Dock (hidden on /jobs/[id] where the 5-tab editor dock lives) */}
      {authenticated && !isJobStudioRoute && (
        <nav
          aria-label="Mobile navigation"
          className="md:hidden fixed inset-x-3 bottom-[max(0.75rem,env(safe-area-inset-bottom))] z-40 glass-bar rounded-full px-1.5 py-1 flex items-center justify-around gap-1"
        >
          <Link
            href="/dashboard"
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-full min-h-[44px] px-2 py-2 text-xs font-semibold transition-colors ${
              pathname?.startsWith("/dashboard") || pathname?.startsWith("/jobs")
                ? "bg-[#181715] text-[#FCFBF8]"
                : "text-[#5E5A53]"
            }`}
          >
            <LayoutDashboard className="h-3.5 w-3.5" />
            <span>Dashboard</span>
          </Link>
          <Link
            href="/brand-kit"
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-full min-h-[44px] px-2 py-2 text-xs font-semibold transition-colors ${
              pathname?.startsWith("/brand-kit")
                ? "bg-[#181715] text-[#FCFBF8]"
                : "text-[#5E5A53]"
            }`}
          >
            <Bookmark className="h-3.5 w-3.5" />
            <span>Brand Kit</span>
          </Link>
          <Link
            href="/billing"
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-full min-h-[44px] px-2 py-2 text-xs font-semibold transition-colors ${
              pathname?.startsWith("/billing")
                ? "bg-[#181715] text-[#FCFBF8]"
                : "text-[#5E5A53]"
            }`}
          >
            <CreditCard className="h-3.5 w-3.5" />
            <span>Billing</span>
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
