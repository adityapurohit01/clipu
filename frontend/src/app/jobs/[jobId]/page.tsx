"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  Clock,
  Copy,
  Download,
  Edit3,
  Film,
  Image as ImageIcon,
  Loader2,
  Package,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Sliders,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  downloadExportKitZip,
  downloadSignedAsset,
  formatCopyForInstagram,
  formatCopyForYouTube,
  getJob,
  mediaUrl,
  updateClipManifestAndRerender,
} from "@/lib/api";
import { useAuth } from "@/lib/supabase";
import { ClipSummary, JobRecord } from "@/types/manifest";

function formatDurationMMSS(sec: number): string {
  const clamped = Math.min(180, Math.max(0, Math.round(sec)));
  const m = Math.floor(clamped / 60);
  const s = clamped % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function formatPlatformBadge(bp?: string): string {
  if (bp === "youtube_shorts") return "Best: YT Shorts";
  if (bp === "instagram_reels") return "Best: IG Reels";
  return "YT Shorts + IG Reels";
}

function expiryLabel(expiresAt?: string | null, expired?: boolean): string | null {
  if (expired) return "Assets Expired";
  if (!expiresAt) return null;
  const ms = new Date(expiresAt).getTime() - Date.now();
  if (Number.isNaN(ms)) return null;
  if (ms <= 0) return "Assets Expired";
  const days = Math.max(1, Math.ceil(ms / (1000 * 60 * 60 * 24)));
  return `Expires in ${days}d`;
}

export default function JobStudioPage() {
  const params = useParams<{ jobId: string }>();
  const jobId = params?.jobId || "";
  const router = useRouter();
  const { loading: authLoading, authenticated, refreshBilling } = useAuth();

  const [job, setJob] = useState<JobRecord | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [selectedIndex, setSelectedIndex] = useState(0);
  const [stageView, setStageView] = useState<"video" | "thumb_text" | "thumb_clean">("video");
  const [copyTab, setCopyTab] = useState<"youtube" | "instagram">("youtube");
  const [includeCredit, setIncludeCredit] = useState(true);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const [hookDraft, setHookDraft] = useState("");
  const [rerenderingHook, setRerenderingHook] = useState(false);
  const [downloadingKey, setDownloadingKey] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);

  useEffect(() => {
    if (!authLoading && !authenticated) {
      router.replace("/login");
    }
  }, [authLoading, authenticated, router]);

  const loadJob = useCallback(async () => {
    if (!jobId || !authenticated) return;
    try {
      const data = await getJob(jobId);
      setJob(data);
      setErrorMsg(null);
      const st = (data.status || "").toLowerCase();
      if (st === "completed" || st === "failed") {
        void refreshBilling();
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load job");
    } finally {
      setLoading(false);
    }
  }, [jobId, authenticated, refreshBilling]);

  useEffect(() => {
    void loadJob();
  }, [loadJob]);

  useEffect(() => {
    if (!job) return;
    const st = (job.status || "").toLowerCase();
    const isActive = st === "queued" || st === "processing" || st === "running";
    if (!isActive) return;
    const id = setInterval(() => {
      void loadJob();
    }, 2500);
    return () => clearInterval(id);
  }, [job, loadJob]);

  const clips: ClipSummary[] = job?.clips || [];
  const selectedClip: ClipSummary | null = clips[selectedIndex] ?? clips[0] ?? null;

  useEffect(() => {
    if (selectedClip) {
      setHookDraft(selectedClip.on_screen_hook || selectedClip.hook_title || "");
      setIsPlaying(false);
    }
  }, [selectedClip?.clip_id]);

  // Arrow Left / Right filmstrip keyboard navigation
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (clips.length <= 1) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSelectedIndex((i) => Math.max(0, i - 1));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setSelectedIndex((i) => Math.min(clips.length - 1, i + 1));
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [clips.length]);

  async function handleCopy(key: string, text: string) {
    if (!text) return;
    await navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1600);
  }

  async function handleSaveHookAndRerender() {
    if (!job || !selectedClip) return;
    setRerenderingHook(true);
    setToast(null);
    try {
      const updatedManifest = {
        ...selectedClip.manifest,
        on_screen_hook: hookDraft.trim(),
        hook_title: hookDraft.trim() || selectedClip.manifest.hook_title,
        show_hook_banner: Boolean(hookDraft.trim()),
      };
      const jid = job.id || job.job_id || jobId;
      await updateClipManifestAndRerender(jid, selectedClip.clip_id, updatedManifest);
      await loadJob();
      setToast("On-screen hook saved and clip re-rendered.");
    } catch (err) {
      setToast(err instanceof Error ? err.message : "Failed to re-render hook");
    } finally {
      setRerenderingHook(false);
    }
  }

  async function handleDownloadZip() {
    if (!job || !selectedClip) return;
    setDownloadingKey("zip");
    try {
      await downloadExportKitZip(job.id || job.job_id || jobId, selectedClip.clip_id);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "ZIP export failed");
    } finally {
      setDownloadingKey(null);
    }
  }

  async function handleDownloadAsset(asset: "video" | "thumb_text" | "thumb_clean") {
    if (!job || !selectedClip) return;
    setDownloadingKey(asset);
    try {
      const ext = asset === "video" ? "mp4" : "jpg";
      await downloadSignedAsset(
        job.id || job.job_id || jobId,
        selectedClip.clip_id,
        asset,
        `${selectedClip.clip_id}_${asset}.${ext}`
      );
    } catch (err) {
      setToast(err instanceof Error ? err.message : "Download failed");
    } finally {
      setDownloadingKey(null);
    }
  }

  function togglePlay() {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      void v.play();
      setIsPlaying(true);
    } else {
      v.pause();
      setIsPlaying(false);
    }
  }

  if (loading || authLoading) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center text-sm text-[#5E5A53]">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#E54826]" />
        Loading Creator Export Studio…
      </div>
    );
  }

  if (errorMsg || !job) {
    return (
      <div className="mx-auto max-w-xl px-4 py-16">
        <div className="clay-card p-8 text-center space-y-4">
          <AlertCircle className="mx-auto h-8 w-8 text-[#E54826]" />
          <p className="font-display text-lg font-bold text-[#181715]">
            {errorMsg || "Job not found"}
          </p>
          <Link href="/dashboard" className="clay-button clay-button-paper px-5 py-2.5 text-xs">
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Studio
          </Link>
        </div>
      </div>
    );
  }

  const jid = job.id || job.job_id || jobId;
  const st = (job.status || "").toLowerCase();
  const isFailed = st === "failed";
  const isActive = st === "queued" || st === "processing" || st === "running";
  const pct = Math.min(100, Math.max(0, Math.round(job.progress || 0)));
  const isExpired = Boolean(job.assets_expired || selectedClip?.assets_expired);
  const expText = expiryLabel(job.expires_at, isExpired);
  const titleText =
    job.source_title ||
    job.source_metadata?.source_title ||
    job.original_filename ||
    job.source_url ||
    job.source_value ||
    jid;

  const activeVideoUrl = mediaUrl(
    selectedClip?.preview_video_url || selectedClip?.video_url
  );
  const activeThumbTextUrl = mediaUrl(
    selectedClip?.preview_thumb_text_url ||
      selectedClip?.thumb_text_url ||
      selectedClip?.thumbnail_url
  );
  const activeThumbCleanUrl = mediaUrl(
    selectedClip?.preview_thumb_clean_url ||
      selectedClip?.thumb_clean_url ||
      selectedClip?.thumbnail_clean_url
  );

  const ytCopy = selectedClip ? formatCopyForYouTube(selectedClip, includeCredit) : null;
  const igCopy = selectedClip ? formatCopyForInstagram(selectedClip, includeCredit) : "";
  const scrapedSet = new Set(
    (selectedClip?.scraped_tags_used || []).map((t) => t.toLowerCase())
  );

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 pt-6 pb-16 sm:px-6">
      {/* Top Breadcrumb & Job Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <Link
            href="/dashboard"
            className="clay-pill px-3.5 py-1.5 text-xs font-semibold text-[#181715]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Studio
          </Link>
          <div className="min-w-0">
            <h1 className="font-display text-lg font-bold text-[#181715] truncate max-w-xl">
              {titleText}
            </h1>
            <p className="font-mono text-[11px] text-[#5E5A53]">
              {jid} • {job.credits_reserved ?? 0} cr •{" "}
              {job.is_watermarked ? "Watermark (Free)" : "Clean 1080p HD"}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {job.credits_refunded && (
            <span className="inline-flex items-center gap-1 rounded-full bg-[#168457]/12 px-3 py-1 font-mono text-xs font-semibold text-[#168457]">
              <RotateCcw className="h-3.5 w-3.5" />
              Credits Refunded
            </span>
          )}
          {expText && (
            <span
              className={`inline-flex items-center gap-1 rounded-full px-3 py-1 font-mono text-xs font-medium ${
                isExpired
                  ? "bg-[#E54826]/15 text-[#E54826]"
                  : "bg-[#EAE5DC] text-[#5E5A53]"
              }`}
            >
              <Clock className="h-3.5 w-3.5" />
              {expText}
            </span>
          )}
          <button
            type="button"
            onClick={() => void loadJob()}
            className="clay-pill px-3 py-1.5 text-xs font-medium text-[#5E5A53] hover:text-[#181715]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {/* Processing State Banner */}
      {isActive && (
        <div className="clay-card p-6 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <Loader2 className="h-5 w-5 animate-spin text-[#E54826]" />
              <div>
                <p className="font-display text-base font-bold text-[#181715]">
                  {job.stage || "Processing video…"}
                </p>
                <p className="text-xs text-[#5E5A53]">
                  Clips appear below as soon as rendering finishes. Polling automatically.
                </p>
              </div>
            </div>
            <span className="font-mono text-sm font-bold tabular-nums text-[#E54826]">
              {pct}%
            </span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-[#EAE5DC]">
            <div
              className="h-full bg-[#E54826] transition-all duration-300"
              style={{ width: `${Math.max(4, pct)}%` }}
            />
          </div>
        </div>
      )}

      {/* Failed State */}
      {isFailed && (
        <div className="clay-card border-[#E54826]/30 p-6 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-[#E54826]" />
            <div>
              <p className="font-display text-base font-bold text-[#181715]">
                Job could not complete
              </p>
              <p className="text-xs text-[#5E5A53]">
                {job.error || "Pipeline stopped before any clips finished."}
              </p>
            </div>
          </div>
          {job.credits_refunded && (
            <span className="rounded-full bg-[#168457]/12 px-3 py-1.5 font-mono text-xs font-semibold text-[#168457]">
              Full Credit Refund Applied
            </span>
          )}
        </div>
      )}

      {/* Empty Completed State */}
      {!isActive && !isFailed && clips.length === 0 && (
        <div className="clay-card p-10 text-center space-y-2">
          <Film className="mx-auto h-8 w-8 text-[#5E5A53]" />
          <p className="font-display text-base font-bold text-[#181715]">
            No usable clips were extracted
          </p>
          <p className="text-xs text-[#5E5A53]">
            Any reserved credits are automatically refunded when 0 clips render.
          </p>
        </div>
      )}

      {/* Main Split Studio: Left Cinema Stage + Right Paper Inspector */}
      {selectedClip && (
        <>
          <div className="grid gap-6 lg:grid-cols-12 items-start">
            {/* LEFT: Warm Cinema-Charcoal Stage */}
            <div className="lg:col-span-5 rounded-[26px] bg-[#171614] p-5 sm:p-6 shadow-clay border border-[#181715]/20 flex flex-col items-center space-y-4">
              {/* Top Stage Bar: Media Switcher */}
              <div className="w-full flex items-center justify-between gap-2">
                <div className="glass-stage-hud inline-flex rounded-full p-1 text-[11px] font-medium">
                  {(
                    [
                      { id: "video", label: "Video" },
                      { id: "thumb_text", label: "Text Thumb" },
                      { id: "thumb_clean", label: "Clean Thumb" },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setStageView(tab.id)}
                      className={`rounded-full px-3 py-1 transition-colors ${
                        stageView === tab.id
                          ? "bg-[#FCFBF8] text-[#181715] font-semibold"
                          : "text-[#FCFBF8]/75 hover:text-[#FCFBF8]"
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                <span className="font-mono text-xs tabular-nums text-[#FCFBF8]/75">
                  {formatDurationMMSS(selectedClip.duration_sec)}
                </span>
              </div>

              {/* Centered 9:16 Preview Frame */}
              <div className="relative w-full max-w-[330px] aspect-[9/16] overflow-hidden rounded-2xl bg-[#23211E] border border-white/10">
                {isExpired ? (
                  <div className="flex h-full flex-col items-center justify-center p-6 text-center text-[#FCFBF8]/70 space-y-2">
                    <Clock className="h-7 w-7 text-[#E54826]" />
                    <p className="font-display text-sm font-bold text-[#FCFBF8]">
                      Export Assets Expired
                    </p>
                    <p className="text-xs">
                      Media files passed their retention window and were purged.
                    </p>
                  </div>
                ) : stageView === "video" ? (
                  <>
                    <video
                      ref={videoRef}
                      key={activeVideoUrl}
                      src={activeVideoUrl}
                      playsInline
                      loop
                      muted={isMuted}
                      onPlay={() => setIsPlaying(true)}
                      onPause={() => setIsPlaying(false)}
                      onClick={togglePlay}
                      className="h-full w-full cursor-pointer object-cover"
                    />
                    {/* Floating Glass Transport HUD */}
                    <div className="glass-stage-hud absolute bottom-3 left-3 right-3 flex items-center justify-between rounded-full px-3 py-1.5 text-[#FCFBF8]">
                      <button
                        type="button"
                        onClick={togglePlay}
                        className="flex items-center gap-1.5 text-xs font-semibold"
                      >
                        {isPlaying ? (
                          <Pause className="h-3.5 w-3.5" />
                        ) : (
                          <Play className="h-3.5 w-3.5 fill-current" />
                        )}
                        <span>{isPlaying ? "Pause" : "Play"}</span>
                      </button>

                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => setIsMuted((m) => !m)}
                          className="rounded-full p-1 hover:bg-white/10"
                          aria-label={isMuted ? "Unmute" : "Mute"}
                        >
                          {isMuted ? (
                            <VolumeX className="h-3.5 w-3.5" />
                          ) : (
                            <Volume2 className="h-3.5 w-3.5" />
                          )}
                        </button>
                      </div>
                    </div>
                  </>
                ) : stageView === "thumb_text" ? (
                  activeThumbTextUrl ? (
                    <img
                      src={activeThumbTextUrl}
                      alt="9:16 Thumbnail with text overlay"
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full items-center justify-center text-xs text-[#FCFBF8]/60">
                      Text thumbnail unavailable
                    </div>
                  )
                ) : activeThumbCleanUrl ? (
                  <img
                    src={activeThumbCleanUrl}
                    alt="Clean 9:16 Thumbnail"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <div className="flex h-full items-center justify-center text-xs text-[#FCFBF8]/60">
                    Clean thumbnail unavailable
                  </div>
                )}
              </div>

              {/* Crop & Caption Deep Editor Link */}
              {!isExpired && (
                <Link
                  href={`/jobs/${jid}/clips/${selectedClip.clip_id}`}
                  className="glass-stage-hud inline-flex items-center gap-2 rounded-full px-4 py-2 text-xs font-semibold text-[#FCFBF8] hover:bg-white/15"
                >
                  <Sliders className="h-3.5 w-3.5 text-[#E54826]" />
                  Open Shot Crop &amp; Caption Editor
                </Link>
              )}
            </div>

            {/* RIGHT: Warm-Paper Export Inspector */}
            <div className="lg:col-span-7 clay-card p-6 sm:p-7 space-y-6">
              {/* Scores & Arc Badges */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#181715]/10 pb-4">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-full bg-[#E54826]/12 px-3 py-1 font-mono text-xs font-bold tabular-nums text-[#E54826]">
                    YT Shorts {selectedClip.yt_shorts_score ?? selectedClip.virality_score}
                  </span>
                  <span className="rounded-full bg-[#168457]/12 px-3 py-1 font-mono text-xs font-bold tabular-nums text-[#168457]">
                    IG Reels {selectedClip.ig_reels_score ?? selectedClip.virality_score}
                  </span>
                  {selectedClip.arc_type && (
                    <span className="rounded-full bg-[#EAE5DC] px-2.5 py-1 font-mono text-[11px] font-semibold uppercase text-[#181715]">
                      {selectedClip.arc_type}
                    </span>
                  )}
                </div>

                <span className="font-mono text-xs font-semibold text-[#5E5A53]">
                  {formatPlatformBadge(selectedClip.best_platform)}
                </span>
              </div>

              {/* Story Summary & Virality Reason */}
              <div className="space-y-1.5">
                <h2 className="font-display text-xl font-bold text-[#181715]">
                  {selectedClip.hook_title}
                </h2>
                <p className="text-xs leading-relaxed text-[#5E5A53]">
                  {selectedClip.virality_reason}
                </p>
                {(selectedClip.setup_summary || selectedClip.payoff_summary) && (
                  <p className="clay-well px-3.5 py-2 text-xs text-[#181715]">
                    <span className="font-semibold">Arc:</span>{" "}
                    {selectedClip.setup_summary || "Setup"} →{" "}
                    {selectedClip.payoff_summary || "Payoff"}
                  </p>
                )}
              </div>

              {/* Real On-Screen Hook Banner Editor (Zero dead hook_variants UI) */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <label className="flex items-center gap-1.5 text-xs font-semibold text-[#181715]">
                    <Edit3 className="h-3.5 w-3.5 text-[#E54826]" />
                    3.5s On-Screen Hook Banner
                  </label>
                  <span className="font-mono text-[10px] text-[#5E5A53]">
                    {hookDraft.length}/55 chars
                  </span>
                </div>
                <div className="flex flex-wrap gap-2">
                  <input
                    type="text"
                    maxLength={80}
                    value={hookDraft}
                    onChange={(e) => setHookDraft(e.target.value)}
                    placeholder="Opening hook text burned in for 3.5s…"
                    className="flex-1 min-w-[200px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2 text-xs text-[#181715] outline-none focus:border-[#E54826]"
                  />
                  <button
                    type="button"
                    disabled={rerenderingHook || isExpired}
                    onClick={() => void handleSaveHookAndRerender()}
                    className="clay-button clay-button-paper px-3.5 py-2 text-xs"
                  >
                    {rerenderingHook ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <RefreshCw className="h-3.5 w-3.5 text-[#E54826]" />
                    )}
                    Update &amp; Re-Render
                  </button>
                </div>
              </div>

              {/* Platform Copy Tabs + Credit Line Toggle */}
              <div className="clay-well p-4 space-y-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="inline-flex rounded-xl bg-[#EAE5DC] p-1">
                    <button
                      type="button"
                      onClick={() => setCopyTab("youtube")}
                      className={`rounded-lg px-3 py-1 text-xs font-semibold transition-colors ${
                        copyTab === "youtube"
                          ? "bg-[#FCFBF8] text-[#181715] shadow-clay-sm"
                          : "text-[#5E5A53]"
                      }`}
                    >
                      YouTube Shorts
                    </button>
                    <button
                      type="button"
                      onClick={() => setCopyTab("instagram")}
                      className={`rounded-lg px-3 py-1 text-xs font-semibold transition-colors ${
                        copyTab === "instagram"
                          ? "bg-[#FCFBF8] text-[#181715] shadow-clay-sm"
                          : "text-[#5E5A53]"
                      }`}
                    >
                      Instagram Reels
                    </button>
                  </div>

                  {selectedClip.credit_line && (
                    <label className="flex items-center gap-2 text-xs font-medium text-[#181715] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={includeCredit}
                        onChange={(e) => setIncludeCredit(e.target.checked)}
                        className="accent-[#E54826]"
                      />
                      Include Creator Credit
                    </label>
                  )}
                </div>

                {copyTab === "youtube" && ytCopy ? (
                  <div className="space-y-3">
                    <div>
                      <p className="font-mono text-[10px] uppercase text-[#5E5A53]">
                        YT Shorts Title
                      </p>
                      <p className="mt-0.5 text-sm font-bold text-[#181715]">
                        {ytCopy.title}
                      </p>
                    </div>
                    <div>
                      <p className="font-mono text-[10px] uppercase text-[#5E5A53]">
                        Description &amp; Tags
                      </p>
                      <p className="mt-0.5 whitespace-pre-line text-xs text-[#181715]">
                        {ytCopy.description}
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {(selectedClip.yt_hashtags || []).map((tag) => {
                        const isScraped = scrapedSet.has(tag.toLowerCase());
                        return (
                          <span
                            key={tag}
                            className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] ${
                              isScraped
                                ? "bg-[#168457]/12 text-[#168457] font-semibold"
                                : "bg-[#FCFBF8] text-[#5E5A53] border border-[#181715]/10"
                            }`}
                          >
                            {tag}
                          </span>
                        );
                      })}
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleCopy("yt", ytCopy.full)}
                      className="clay-button clay-button-paper px-3.5 py-2 text-xs"
                    >
                      {copiedKey === "yt" ? (
                        <Check className="h-3.5 w-3.5 text-[#168457]" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      {copiedKey === "yt" ? "Copied YouTube Copy!" : "Copy for YouTube"}
                    </button>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div>
                      <p className="font-mono text-[10px] uppercase text-[#5E5A53]">
                        Instagram Reels Caption &amp; Tags
                      </p>
                      <p className="mt-0.5 whitespace-pre-line text-xs text-[#181715]">
                        {igCopy}
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {(selectedClip.ig_hashtags || []).map((tag) => {
                        const isScraped = scrapedSet.has(tag.toLowerCase());
                        return (
                          <span
                            key={tag}
                            className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] ${
                              isScraped
                                ? "bg-[#168457]/12 text-[#168457] font-semibold"
                                : "bg-[#FCFBF8] text-[#5E5A53] border border-[#181715]/10"
                            }`}
                          >
                            {tag}
                          </span>
                        );
                      })}
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleCopy("ig", igCopy)}
                      className="clay-button clay-button-paper px-3.5 py-2 text-xs"
                    >
                      {copiedKey === "ig" ? (
                        <Check className="h-3.5 w-3.5 text-[#168457]" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      {copiedKey === "ig" ? "Copied Instagram Copy!" : "Copy for Instagram"}
                    </button>
                  </div>
                )}
              </div>

              {toast && (
                <p className="rounded-xl bg-[#168457]/10 px-3.5 py-2 text-xs font-medium text-[#168457]">
                  {toast}
                </p>
              )}

              {/* Primary Export Actions (All Authenticated Fetch / Signed URLs) */}
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button
                  type="button"
                  disabled={isExpired || downloadingKey !== null}
                  onClick={() => void handleDownloadZip()}
                  className="clay-button clay-button-rec px-5 py-3 text-sm"
                >
                  {downloadingKey === "zip" ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Package className="h-4 w-4" />
                  )}
                  Download Full Kit (.zip)
                </button>

                <button
                  type="button"
                  disabled={isExpired || downloadingKey !== null}
                  onClick={() => void handleDownloadAsset("video")}
                  className="clay-button clay-button-paper px-4 py-3 text-xs"
                >
                  {downloadingKey === "video" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Download className="h-3.5 w-3.5" />
                  )}
                  MP4
                </button>

                <button
                  type="button"
                  disabled={isExpired || downloadingKey !== null}
                  onClick={() =>
                    void handleDownloadAsset(
                      stageView === "thumb_clean" ? "thumb_clean" : "thumb_text"
                    )
                  }
                  className="clay-button clay-button-paper px-4 py-3 text-xs"
                >
                  {downloadingKey?.startsWith("thumb") ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <ImageIcon className="h-3.5 w-3.5" />
                  )}
                  Thumb .jpg
                </button>
              </div>
            </div>
          </div>

          {/* Bottom Scrollable Clip Filmstrip (Arrow Left / Right Navigable) */}
          {clips.length > 0 && (
            <section className="space-y-3 pt-2">
              <div className="flex items-center justify-between">
                <p className="font-mono text-xs uppercase tracking-wider text-[#5E5A53]">
                  Clips Filmstrip ({selectedIndex + 1} / {clips.length})
                </p>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={selectedIndex === 0}
                    onClick={() => setSelectedIndex((i) => Math.max(0, i - 1))}
                    className="clay-pill p-1.5 disabled:opacity-40"
                    aria-label="Previous clip"
                  >
                    <ArrowLeft className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={selectedIndex >= clips.length - 1}
                    onClick={() =>
                      setSelectedIndex((i) => Math.min(clips.length - 1, i + 1))
                    }
                    className="clay-pill p-1.5 disabled:opacity-40"
                    aria-label="Next clip"
                  >
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              <div className="flex gap-3 overflow-x-auto pb-2">
                {clips.map((c, idx) => {
                  const active = idx === selectedIndex;
                  const thumbUrl = mediaUrl(
                    c.preview_thumb_text_url ||
                      c.thumb_text_url ||
                      c.thumbnail_url ||
                      c.thumb_clean_url
                  );
                  return (
                    <button
                      key={c.clip_id}
                      type="button"
                      onClick={() => setSelectedIndex(idx)}
                      className={`clay-card flex shrink-0 items-center gap-3 p-2.5 text-left transition-all w-64 ${
                        active ? "ring-2 ring-[#E54826]" : "opacity-85 hover:opacity-100"
                      }`}
                    >
                      <div className="h-16 w-10 shrink-0 overflow-hidden rounded-xl bg-[#171614]">
                        {thumbUrl ? (
                          <img
                            src={thumbUrl}
                            alt={c.hook_title}
                            className="h-full w-full object-cover"
                          />
                        ) : (
                          <div className="flex h-full items-center justify-center text-[10px] font-mono text-white/50">
                            9:16
                          </div>
                        )}
                      </div>
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex items-center justify-between gap-1 font-mono text-[10px]">
                          <span className="font-bold text-[#E54826] tabular-nums">
                            {c.virality_score} pts
                          </span>
                          <span className="text-[#5E5A53] tabular-nums">
                            {formatDurationMMSS(c.duration_sec)}
                          </span>
                        </div>
                        <p className="truncate text-xs font-bold text-[#181715]">
                          {c.hook_title}
                        </p>
                        <p className="truncate font-mono text-[10px] text-[#5E5A53]">
                          {(
                            (c.layouts && c.layouts.length > 0
                              ? c.layouts
                              : Array.from(
                                  new Set(
                                    (c.manifest?.shots || []).map((s) => s.layout)
                                  )
                                )) || ["TRACK"]
                          ).join(" • ")}
                        </p>
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
