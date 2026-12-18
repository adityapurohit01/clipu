"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  ArrowUpRight,
  Ban,
  CheckCircle2,
  Flame,
  HardDrive,
  Loader2,
  Play,
  Plus,
  Radar,
  RefreshCw,
  ShieldCheck,
  Trash2,
  TrendingUp,
} from "lucide-react";
import {
  addWatchedChannel,
  deleteWatchedChannel,
  fetchSystemHealth,
  forceQueueDiscoveredVideo,
  getAutopilotConfig,
  getAutopilotHistory,
  listWatchedChannels,
  runSystemCleanup,
  skipDiscoveredVideo,
  toggleWatchedChannel,
  triggerAutopilotScan,
  updateAutopilotConfig,
} from "@/lib/api";
import {
  AutopilotConfig,
  AutopilotScanResult,
  DiscoveredVideo,
  SystemHealth,
  WatchedChannel,
} from "@/types/manifest";

const SHOW_AUTOPILOT =
  process.env.NEXT_PUBLIC_ENABLE_PERSONAL_AUTOPILOT === "true" ||
  process.env.NEXT_PUBLIC_ENABLE_LEGACY_AUTOPILOT === "true";

function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

const ALL_CATEGORIES = [
  { key: "comedy", label: "Comedy" },
  { key: "vlog", label: "Vlogs" },
  { key: "gaming_stream", label: "Gaming Streams" },
  { key: "podcast", label: "Podcasts" },
];

const ALL_REGIONS = ["IN", "US", "GLOBAL"];

export default function AutopilotPage() {
  const [config, setConfig] = useState<AutopilotConfig | null>(null);
  const [channels, setChannels] = useState<WatchedChannel[]>([]);
  const [history, setHistory] = useState<DiscoveredVideo[]>([]);
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [scanResult, setScanResult] = useState<AutopilotScanResult | null>(null);
  const [scanning, setScanning] = useState(false);
  const [sysHealth, setSysHealth] = useState<SystemHealth | null>(null);
  const [cleaningDisk, setCleaningDisk] = useState(false);
  const [cleanupToast, setCleanupToast] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Add channel form
  const [handleInput, setHandleInput] = useState("");
  const [chCategory, setChCategory] = useState("comedy");
  const [chRegion, setChRegion] = useState("IN");
  const [chLang, setChLang] = useState("hinglish_pro");
  const [addingCh, setAddingCh] = useState(false);

  const loadAll = useCallback(async () => {
    if (!SHOW_AUTOPILOT) return;
    try {
      const [cfg, chs, hist, health] = await Promise.all([
        getAutopilotConfig(),
        listWatchedChannels(),
        getAutopilotHistory(statusFilter),
        fetchSystemHealth().catch(() => null),
      ]);
      setConfig(cfg);
      setChannels(chs);
      setHistory(hist);
      if (health) setSysHealth(health);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed loading Autopilot");
    }
  }, [statusFilter]);

  async function handleCleanRawDownloads() {
    setCleaningDisk(true);
    setCleanupToast(null);
    setErrorMsg(null);
    try {
      const res = await runSystemCleanup(true);
      const lockedNote =
        res.skipped_locked_count > 0
          ? ` (${res.skipped_locked_count} locked file${res.skipped_locked_count > 1 ? "s" : ""} skipped)`
          : "";
      setCleanupToast(
        `Freed ${formatBytes(res.freed_bytes)} across ${res.deleted_files_count} raw files${lockedNote}.`
      );
      const refreshed = await fetchSystemHealth().catch(() => null);
      if (refreshed) setSysHealth(refreshed);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Cleanup failed");
    } finally {
      setCleaningDisk(false);
    }
  }

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  async function patchConfig(patch: Partial<AutopilotConfig>) {
    try {
      const updated = await updateAutopilotConfig(patch);
      setConfig(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed saving config");
    }
  }

  function toggleCategory(cat: string) {
    if (!config) return;
    const exists = config.enabled_categories.includes(cat);
    const next = exists
      ? config.enabled_categories.filter((c) => c !== cat)
      : [...config.enabled_categories, cat];
    if (next.length > 0) patchConfig({ enabled_categories: next });
  }

  function toggleRegion(reg: string) {
    if (!config) return;
    const exists = config.enabled_regions.includes(reg);
    const next = exists
      ? config.enabled_regions.filter((r) => r !== reg)
      : [...config.enabled_regions, reg];
    if (next.length > 0) patchConfig({ enabled_regions: next });
  }

  async function handleScan(dryRun: boolean) {
    setErrorMsg(null);
    setScanning(true);
    try {
      const res = await triggerAutopilotScan(dryRun);
      setScanResult(res);
      await loadAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Autopilot scan failed");
    } finally {
      setScanning(false);
    }
  }

  async function handleAddChannel(e: React.FormEvent) {
    e.preventDefault();
    if (!handleInput.trim()) return;
    setErrorMsg(null);
    setAddingCh(true);
    try {
      await addWatchedChannel({
        handle_or_url: handleInput.trim(),
        category: chCategory,
        region: chRegion,
        language_mode: chLang,
      });
      setHandleInput("");
      await loadAll();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not add channel");
    } finally {
      setAddingCh(false);
    }
  }

  if (!SHOW_AUTOPILOT) {
    return (
      <div className="mx-auto max-w-xl rounded-2xl border border-zinc-800 bg-zinc-900/70 p-8 text-center space-y-3">
        <h1 className="text-lg font-bold text-white">Personal Autopilot Disabled</h1>
        <p className="text-xs text-zinc-400">
          Personal Autopilot is disabled in Clipu SaaS mode. Set{" "}
          <code>ENABLE_PERSONAL_AUTOPILOT=true</code> and{" "}
          <code>NEXT_PUBLIC_ENABLE_PERSONAL_AUTOPILOT=true</code> to re-enable it locally.
        </p>
        <Link
          href="/dashboard"
          className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
        >
          Back to Workspace
        </Link>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      {/* System Health & Storage Card */}
      {sysHealth && (
        <section className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="inline-flex items-center gap-1.5 font-semibold text-zinc-200">
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
                System Health
              </span>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  sysHealth.yt_dlp_version
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                }`}
              >
                yt-dlp {sysHealth.yt_dlp_version || "missing"}
                {sysHealth.yt_dlp_ejs_installed ? " + ejs" : ""}
              </span>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  sysHealth.js_runtime.status === "ok"
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-amber-500/40 bg-amber-500/10 text-amber-300"
                }`}
              >
                JS Runtime:{" "}
                {sysHealth.js_runtime.name
                  ? `${sysHealth.js_runtime.name} ${sysHealth.js_runtime.version || ""}`
                  : "Missing Warning"}
              </span>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  sysHealth.ffmpeg_ok
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                }`}
              >
                FFmpeg{sysHealth.h264_amf_available ? "/AMF" : ""}
                {sysHealth.libass_available ? " + libass" : ""}
              </span>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  sysHealth.cookies_file_status === "ok"
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : sysHealth.cookies_file_status === "missing_or_unreadable"
                      ? "border-amber-500/40 bg-amber-500/10 text-amber-300"
                      : "border-zinc-700 bg-zinc-950 text-zinc-400"
                }`}
              >
                Cookies:{" "}
                {sysHealth.cookies_file_status === "not_configured"
                  ? "Optional"
                  : sysHealth.cookies_file_status}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs">
              <div className="inline-flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 text-zinc-300">
                <HardDrive className="h-3.5 w-3.5 text-indigo-400" />
                <span>Free SSD: {sysHealth.storage.free_disk_gb} GB</span>
                <span className="text-zinc-600">|</span>
                <span className="text-amber-300">
                  Raw Cache: {formatBytes(sysHealth.storage.raw_cache_bytes)}
                </span>
              </div>
              <button
                type="button"
                onClick={handleCleanRawDownloads}
                disabled={cleaningDisk}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50"
              >
                {cleaningDisk ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash2 className="h-3.5 w-3.5 text-amber-400" />
                )}
                Clean Raw Downloads Now
              </button>
            </div>
          </div>

          {cleanupToast && (
            <div className="mt-3 flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">
              <CheckCircle2 className="h-4 w-3.5 shrink-0" />
              <span>{cleanupToast}</span>
            </div>
          )}
        </section>
      )}

      {/* Header & Controls */}
      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/70 p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-300">
              <Radar className="h-3.5 w-3.5" />
              Daily Trending Autopilot
            </div>
            <h1 className="text-xl font-bold text-white">
              Zero-Repeat Trending YouTube Discovery &amp; Queueing
            </h1>
            <p className="text-xs text-zinc-400">
              Fetches zero-quota RSS + quota-guarded YouTube Data API trends, filters Shorts/Music/Live,
              scores breakout velocity, deduplicates across 14 days, and queues Top N sequentially.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => handleScan(true)}
              disabled={scanning}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3.5 py-2 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50"
            >
              {scanning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
              Preview Dry Run
            </button>
            <button
              type="button"
              onClick={() => handleScan(false)}
              disabled={scanning}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {scanning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Flame className="h-3.5 w-3.5" />}
              Scan Today&apos;s Top {config?.daily_limit ?? 5} Now
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="mt-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            {errorMsg}
          </div>
        )}

        {config && (
          <div className="mt-5 grid gap-4 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4 sm:grid-cols-4">
            <label className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs">
              <span className="font-medium text-zinc-200">Daily Cron Enabled</span>
              <input
                type="checkbox"
                checked={config.autopilot_enabled}
                onChange={(e) => patchConfig({ autopilot_enabled: e.target.checked })}
                className="h-4 w-4 accent-indigo-500"
              />
            </label>

            <label className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs">
              <span className="text-zinc-300">Run Time</span>
              <input
                type="time"
                value={`${String(config.schedule_hour).padStart(2, "0")}:${String(
                  config.schedule_minute
                ).padStart(2, "0")}`}
                onChange={(e) => {
                  const [hh, mm] = e.target.value.split(":").map(Number);
                  if (!Number.isNaN(hh) && !Number.isNaN(mm)) {
                    patchConfig({ schedule_hour: hh, schedule_minute: mm });
                  }
                }}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
              />
            </label>

            <label className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs">
              <span className="text-zinc-300">Daily Top-N Cap</span>
              <select
                value={config.daily_limit}
                onChange={(e) => patchConfig({ daily_limit: Number(e.target.value) })}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
              >
                {[1, 3, 5, 8, 10].map((n) => (
                  <option key={n} value={n}>
                    Top {n}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs">
              <span className="text-zinc-300">Auto-Queue Picks</span>
              <input
                type="checkbox"
                checked={config.auto_queue}
                onChange={(e) => patchConfig({ auto_queue: e.target.checked })}
                className="h-4 w-4 accent-indigo-500"
              />
            </label>

            <div className="flex flex-wrap items-center gap-1.5 sm:col-span-2">
              <span className="mr-1 text-[11px] text-zinc-500">Categories:</span>
              {ALL_CATEGORIES.map((c) => {
                const active = config.enabled_categories.includes(c.key);
                return (
                  <button
                    key={c.key}
                    type="button"
                    onClick={() => toggleCategory(c.key)}
                    className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition ${
                      active
                        ? "bg-indigo-600 text-white"
                        : "border border-zinc-700 bg-zinc-900 text-zinc-400"
                    }`}
                  >
                    {c.label}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-1.5 sm:col-span-2">
              <span className="mr-1 text-[11px] text-zinc-500">Regions:</span>
              {ALL_REGIONS.map((reg) => {
                const active = config.enabled_regions.includes(reg);
                return (
                  <button
                    key={reg}
                    type="button"
                    onClick={() => toggleRegion(reg)}
                    className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition ${
                      active
                        ? "bg-emerald-600 text-white"
                        : "border border-zinc-700 bg-zinc-900 text-zinc-400"
                    }`}
                  >
                    {reg}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* Latest Scan Ranked Picks */}
      {scanResult && (
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              {scanResult.dry_run ? "Dry-Run Top Picks Preview" : "Queued Today's Top Picks"}
            </h2>
            <span className="text-xs text-zinc-400">
              Scanned {scanResult.total_scanned} &rarr; Pre-filtered {scanResult.after_prefilters} &rarr;
              Unique {scanResult.after_dedup} &rarr; Selected {scanResult.selected_count}
            </span>
          </div>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {scanResult.picks.map((vid) => (
              <div
                key={vid.youtube_video_id}
                className="flex flex-col overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/70"
              >
                <div className="relative aspect-video bg-black">
                  <img
                    src={vid.thumbnail_url}
                    alt={vid.title}
                    className="h-full w-full object-cover"
                  />
                  <span className="absolute left-2.5 top-2.5 rounded bg-indigo-600/90 px-2 py-0.5 text-[10px] font-semibold uppercase text-white">
                    {vid.category}
                  </span>
                  <span className="absolute right-2.5 top-2.5 rounded bg-black/80 px-2 py-0.5 text-[10px] font-semibold text-amber-300">
                    {vid.outlier_multiplier.toFixed(1)}x avg
                  </span>
                </div>
                <div className="flex flex-1 flex-col justify-between space-y-3 p-4">
                  <div className="space-y-1.5">
                    <h3 className="line-clamp-2 text-sm font-semibold text-zinc-100">{vid.title}</h3>
                    <div className="flex flex-wrap items-center gap-2 text-[11px] text-zinc-400">
                      <span>{vid.channel_name}</span>
                      <span>•</span>
                      <span className="inline-flex items-center gap-1 text-emerald-300">
                        <TrendingUp className="h-3 w-3" />
                        {Math.round(vid.velocity_per_hr).toLocaleString()} views/hr
                      </span>
                    </div>
                    {vid.llm_clippability_reason && (
                      <p className="text-[11px] text-zinc-400">{vid.llm_clippability_reason}</p>
                    )}
                  </div>
                  <div className="flex items-center justify-between gap-2 pt-1 text-xs">
                    <span className="rounded-full border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[10px] text-zinc-300">
                      {vid.status}
                    </span>
                    {vid.clipforge_job_id ? (
                      <Link
                        href={`/jobs/${vid.clipforge_job_id}`}
                        className="inline-flex items-center gap-1 text-indigo-400 hover:underline"
                      >
                        Open Job <ArrowUpRight className="h-3.5 w-3.5" />
                      </Link>
                    ) : (
                      <button
                        type="button"
                        onClick={() => forceQueueDiscoveredVideo(vid.youtube_video_id).then(loadAll)}
                        className="inline-flex items-center gap-1 rounded bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
                      >
                        <Play className="h-3 w-3" /> Queue Now
                      </button>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Watched Creators + History Split */}
      <section className="grid gap-6 lg:grid-cols-12">
        {/* Watched Creators Manager */}
        <div className="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5 lg:col-span-5">
          <h2 className="text-base font-semibold text-white">Watched Creators ({channels.length})</h2>

          <form onSubmit={handleAddChannel} className="space-y-2.5 rounded-xl border border-zinc-800 bg-zinc-950/60 p-3">
            <input
              type="text"
              placeholder="@handle, channel URL, or UC... ID"
              value={handleInput}
              onChange={(e) => setHandleInput(e.target.value)}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-100"
            />
            <div className="grid grid-cols-3 gap-2 text-xs">
              <select
                value={chCategory}
                onChange={(e) => setChCategory(e.target.value)}
                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-zinc-100"
              >
                {ALL_CATEGORIES.map((c) => (
                  <option key={c.key} value={c.key}>
                    {c.label}
                  </option>
                ))}
              </select>
              <select
                value={chRegion}
                onChange={(e) => setChRegion(e.target.value)}
                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-zinc-100"
              >
                {ALL_REGIONS.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
              <select
                value={chLang}
                onChange={(e) => setChLang(e.target.value)}
                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-zinc-100"
              >
                <option value="auto_cheap">auto_cheap</option>
                <option value="hindi_clean">hindi_clean</option>
                <option value="hinglish_pro">hinglish_pro</option>
              </select>
            </div>
            <button
              type="submit"
              disabled={addingCh || !handleInput.trim()}
              className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50"
            >
              {addingCh ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
              Add Creator
            </button>
          </form>

          <div className="max-h-96 space-y-2 overflow-y-auto pr-1">
            {channels.map((ch) => (
              <div
                key={ch.id}
                className="flex items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-xs"
              >
                <div className="min-w-0">
                  <div className="truncate font-medium text-zinc-100">{ch.name}</div>
                  <div className="text-[10px] text-zinc-500">
                    {ch.category} • {ch.region} • {ch.language_mode} • med{" "}
                    {ch.median_views.toLocaleString()}
                  </div>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  <input
                    type="checkbox"
                    checked={ch.enabled}
                    onChange={(e) => toggleWatchedChannel(ch.id, e.target.checked).then(loadAll)}
                    className="accent-indigo-500"
                  />
                  <button
                    type="button"
                    onClick={() => deleteWatchedChannel(ch.id).then(loadAll)}
                    className="text-zinc-500 hover:text-rose-400"
                    title="Remove creator"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Processed History Log (Zero Repeats Proof) */}
        <div className="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/70 p-5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-white">
              Discovered &amp; Processed History ({history.length})
            </h2>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200"
            >
              {["ALL", "CANDIDATE", "QUEUED", "PROCESSING", "COMPLETED", "FAILED", "SKIPPED"].map(
                (st) => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                )
              )}
            </select>
          </div>

          {history.length === 0 ? (
            <div className="rounded-xl border border-zinc-800 bg-zinc-950/50 p-8 text-center text-xs text-zinc-500">
              No discovered videos logged yet. Click &ldquo;Preview Dry Run&rdquo; or &ldquo;Scan
              Today&apos;s Top 5 Now&rdquo; above.
            </div>
          ) : (
            <div className="max-h-[460px] space-y-2 overflow-y-auto pr-1">
              {history.map((item) => (
                <div
                  key={item.youtube_video_id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-950/70 p-3 text-xs"
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] font-semibold text-zinc-300">
                        {item.status}
                      </span>
                      <span className="truncate font-medium text-zinc-100">{item.title}</span>
                    </div>
                    <div className="text-[11px] text-zinc-500">
                      {item.channel_name} • {item.category} • {Math.round(item.velocity_per_hr).toLocaleString()}{" "}
                      v/hr ({item.outlier_multiplier.toFixed(1)}x) • ID: {item.youtube_video_id}
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-1.5">
                    {item.clipforge_job_id && (
                      <Link
                        href={`/jobs/${item.clipforge_job_id}`}
                        className="rounded border border-indigo-500/40 bg-indigo-500/10 px-2.5 py-1 text-[11px] text-indigo-300 hover:bg-indigo-500/20"
                      >
                        Job
                      </Link>
                    )}
                    {item.status !== "SKIPPED" && item.status !== "COMPLETED" && (
                      <button
                        type="button"
                        onClick={() => skipDiscoveredVideo(item.youtube_video_id).then(loadAll)}
                        className="inline-flex items-center gap-1 rounded border border-zinc-700 px-2 py-1 text-[11px] text-zinc-400 hover:text-white"
                      >
                        <Ban className="h-3 w-3" /> Skip
                      </button>
                    )}
                    {(item.status === "CANDIDATE" || item.status === "FAILED" || item.status === "SKIPPED") && (
                      <button
                        type="button"
                        onClick={() => forceQueueDiscoveredVideo(item.youtube_video_id).then(loadAll)}
                        className="inline-flex items-center gap-1 rounded bg-indigo-600 px-2.5 py-1 text-[11px] text-white hover:bg-indigo-500"
                      >
                        <Play className="h-3 w-3" /> Force Queue
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
