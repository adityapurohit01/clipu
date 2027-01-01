"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  Clock,
  ExternalLink,
  Film,
  Flame,
  Link2,
  Loader2,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  TrendingUp,
  UploadCloud,
  X,
  Zap,
} from "lucide-react";
import {
  ApiError,
  YouTubePreviewMeta,
  createR2UploadJob,
  createUrlJob,
  dismissTrendingTop5,
  estimateFileJob,
  estimateUrlJob,
  fetchTrendingTop5,
  getTrendingTop5Status,
  isWorkerConfigured,
  listBrandKits,
  listJobs,
  listLooks,
  createScriptJob,
  previewDepthSingleFrame,
  probeYouTubeMetadata,
  uploadFileViaPresignedR2,
  uploadVideoJob,
} from "@/lib/api";
import { useAuth } from "@/lib/supabase";
import { LookPresetCarousel } from "@/components/LookPresetCarousel";
import { TemplatePickerGrid } from "@/components/TemplatePickerGrid";
import { formatProcessDuration } from "@/lib/time";
import {
  AutopilotScanResult,
  BrandKit,
  CaptionPreset,
  CaptionScript,
  DepthMode,
  DepthRenderMode,
  DiscoveredVideo,
  EstimateResponse,
  JobRecord,
  LookPresetSummary,
  MusicBedType,
  PacingMode,
  STTMode,
  TemplateMode,
} from "@/types/manifest";

const STAGE_STEPS = [
  { key: "ingesting", label: "Ingesting" },
  { key: "transcribing", label: "Transcribing" },
  { key: "finding_hooks", label: "Story Arcs" },
  { key: "analyzing_layouts", label: "Layouts" },
  { key: "rendering", label: "Rendering" },
];

const LANGUAGE_PILLS: { id: STTMode; label: string; hint: string }[] = [
  { id: "auto_cheap", label: "Auto / English", hint: "Whisper v3 Turbo" },
  { id: "hindi_clean", label: "Hindi", hint: "Devanagari forced" },
  { id: "hinglish_pro", label: "Hinglish", hint: "Code-switched mix" },
  { id: "chinese_mixed", label: "Chinese / Mix", hint: "Qwen3 ASR" },
];

const MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024; // 2 GB

function stageIndex(stage: string, status: string): number {
  if ((status || "").toLowerCase() === "completed") return STAGE_STEPS.length;
  const s = (stage || "").toLowerCase();
  if (s.includes("ingest") || s.includes("queue")) return 0;
  if (s.includes("transcrib")) return 1;
  if (s.includes("highlight") || s.includes("hook") || s.includes("arc") || s.includes("slic")) return 2;
  if (s.includes("shot") || s.includes("layout") || s.includes("track") || s.includes("align") || s.includes("smooth")) return 3;
  if (s.includes("render") || s.includes("caption") || s.includes("thumb")) return 4;
  return 0;
}

function formatSec(sec?: number | null): string {
  if (!sec || sec <= 0) return "—";
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function expiryBadge(expiresAt?: string | null, expired?: boolean): { text: string; urgent: boolean } | null {
  if (expired) return { text: "Expired", urgent: true };
  if (!expiresAt) return null;
  const ms = new Date(expiresAt).getTime() - Date.now();
  if (Number.isNaN(ms)) return null;
  if (ms <= 0) return { text: "Expired", urgent: true };
  const days = Math.max(1, Math.ceil(ms / (1000 * 60 * 60 * 24)));
  return { text: `${days}d left`, urgent: days <= 2 };
}

export default function DashboardPage() {
  const router = useRouter();
  const { loading: authLoading, authenticated, billing, refreshBilling } = useAuth();

  const [mode, setMode] = useState<"upload" | "url">("upload");
  const [urlInput, setUrlInput] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const [targetClips, setTargetClips] = useState(5);
  const [maxDurationSec, setMaxDurationSec] = useState(180);
  const [pacingMode, setPacingMode] = useState<PacingMode>("auto_complete");
  const [sttMode, setSttMode] = useState<STTMode>("auto_cheap");
  const [captionPreset, setCaptionPreset] = useState<CaptionPreset>("hormozi_yellow");
  const [templateMode, setTemplateMode] = useState<TemplateMode>("auto");
  const [templateId, setTemplateId] = useState<string>("hormozi_punch");
  const [preferredTemplateIds, setPreferredTemplateIds] = useState<string[]>([
    "desi_podcast_pill",
    "shamani_serif",
  ]);
  const [templateVariant, setTemplateVariant] = useState<"monument" | "kumar">("monument");
  const [depthRenderMode, setDepthRenderMode] = useState<DepthRenderMode>("hero_only");
  const depthMode: DepthMode = depthRenderMode === "full_behind" ? "full_clip" : "selective_burst";
  const [brandKits, setBrandKits] = useState<BrandKit[]>([]);
  const [selectedBrandKitId, setSelectedBrandKitId] = useState<string>("");
  const [looks, setLooks] = useState<LookPresetSummary[]>([]);
  const [lookPreset, setLookPreset] = useState<string>("auto");
  const [lookAccentColor, setLookAccentColor] = useState<string>("");
  const [outputAspect, setOutputAspect] = useState<"9:16" | "1:1" | "16:9">("9:16");
  const [scriptTopic, setScriptTopic] = useState<string>("");
  const [scriptText, setScriptText] = useState<string>("");
  const [includeNleKit, setIncludeNleKit] = useState(false);
  const [previewingDepthFrame, setPreviewingDepthFrame] = useState(false);
  const [depthFramePreviewImg, setDepthFramePreviewImg] = useState<string | null>(null);
  const [depthFramePreviewMsg, setDepthFramePreviewMsg] = useState<string | null>(null);
  const [captionScript, setCaptionScript] = useState<CaptionScript>("original");
  const [showHookBanner, setShowHookBanner] = useState(true);
  const [enableHookReordering, setEnableHookReordering] = useState(false);
  const [enableSilenceTrimming, setEnableSilenceTrimming] = useState(false);
  const [enableAudioPolish, setEnableAudioPolish] = useState(true);
  const [enableDereverb, setEnableDereverb] = useState(false);
  const [enableJumpcuts, setEnableJumpcuts] = useState(true);
  const [enableDynamicZooms, setEnableDynamicZooms] = useState(true);
  const [enableSfx, setEnableSfx] = useState(true);
  const [musicBed, setMusicBed] = useState<MusicBedType>("none");
  const [enableBroll, setEnableBroll] = useState(false);
  const brollUserTouchedRef = useRef(false);
  const [customPrompt, setCustomPrompt] = useState("");
  const [generateEpisodePack, setGenerateEpisodePack] = useState(true);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [estimate, setEstimate] = useState<EstimateResponse | null>(null);
  const [ytPreview, setYtPreview] = useState<YouTubePreviewMeta | null>(null);
  const [estimating, setEstimating] = useState(false);
  const [estimateError, setEstimateError] = useState<string | null>(null);
  const workerConfigured = isWorkerConfigured();

  const [submitting, setSubmitting] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [insufficientCreditsMsg, setInsufficientCreditsMsg] = useState<string | null>(null);

  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [loadingJobs, setLoadingJobs] = useState(true);

  const [trendingLoading, setTrendingLoading] = useState(false);
  const [trendingProgressMsg, setTrendingProgressMsg] = useState<string>("");
  const [trendingResult, setTrendingResult] = useState<AutopilotScanResult | null>(null);
  const [trendingError, setTrendingError] = useState<string | null>(null);
  const [selectedTrendingTitle, setSelectedTrendingTitle] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const composerRef = useRef<HTMLFormElement | null>(null);
  const skipNextUrlDebounceRef = useRef<string | null>(null);
  const prevActiveCountRef = useRef<number>(0);

  useEffect(() => {
    if (!authLoading && !authenticated) {
      router.replace("/login");
    }
  }, [authLoading, authenticated, router]);

  const fetchJobs = useCallback(async () => {
    if (!authenticated) return;
    try {
      const data = await listJobs();
      setJobs(data);
      const activeCount = data.filter((j) => {
        const st = (j.status || "").toLowerCase();
        return st === "queued" || st === "processing" || st === "running";
      }).length;
      if (prevActiveCountRef.current > 0 && activeCount < prevActiveCountRef.current) {
        void refreshBilling();
      }
      prevActiveCountRef.current = activeCount;
    } catch {
      // Ignore transient poll errors
    } finally {
      setLoadingJobs(false);
    }
  }, [authenticated, refreshBilling]);

  const syncTrendingStatus = useCallback(async () => {
    if (!authenticated) return;
    try {
      const st = await getTrendingTop5Status();
      setTrendingLoading(st.scanning);
      setTrendingProgressMsg(st.progress_msg || "");
      if (st.result) {
        setTrendingResult(st.result);
      }
      if (st.error) {
        setTrendingError(st.error);
      } else if (!st.scanning && st.result && st.result.picks.length === 0) {
        setTrendingError("No qualifying new trending videos found right now.");
      } else if (st.scanning) {
        setTrendingError(null);
      }
    } catch {
      // Ignore transient poll errors
    }
  }, [authenticated]);

  useEffect(() => {
    if (authenticated) {
      void fetchJobs();
      void syncTrendingStatus();
      listBrandKits().then(setBrandKits).catch(() => {});
      listLooks().then(setLooks).catch(() => {});
    }
  }, [authenticated, fetchJobs, syncTrendingStatus]);

  useEffect(() => {
    if (!trendingLoading) return;
    const id = setInterval(() => {
      void syncTrendingStatus();
    }, 2000);
    return () => clearInterval(id);
  }, [trendingLoading, syncTrendingStatus]);

  useEffect(() => {
    const hasActive = jobs.some((j) => {
      const st = (j.status || "").toLowerCase();
      return st === "queued" || st === "processing" || st === "running";
    });
    if (!hasActive) return;
    const id = setInterval(() => {
      void fetchJobs();
    }, 2500);
    return () => clearInterval(id);
  }, [jobs, fetchJobs]);

  // Debounced auto-estimate & YouTube metadata preview for YouTube URL
  useEffect(() => {
    if (mode !== "url") return;
    const trimmed = urlInput.trim();
    if (!trimmed || (!trimmed.startsWith("http://") && !trimmed.startsWith("https://"))) {
      setEstimate(null);
      setYtPreview(null);
      setEstimateError(null);
      return;
    }
    if (skipNextUrlDebounceRef.current === trimmed) {
      skipNextUrlDebounceRef.current = null;
      return;
    }
    const timer = setTimeout(async () => {
      setEstimating(true);
      setEstimateError(null);
      const previewPromise = probeYouTubeMetadata(trimmed);
      try {
        const [previewData, res] = await Promise.all([
          previewPromise,
          estimateUrlJob(trimmed, {
            template_id: templateMode === "auto" ? "auto" : templateId,
            template_mode: templateMode,
            preferred_template_ids:
              templateMode === "auto_preferred" ? preferredTemplateIds : undefined,
            depth_mode: depthMode,
            include_nle_kit: includeNleKit,
          }),
        ]);
        setYtPreview(previewData);
        setEstimate(res);
      } catch (err) {
        const previewData = await previewPromise.catch(() => null);
        setYtPreview(previewData);
        setEstimate(null);
        setEstimateError(err instanceof Error ? err.message : "Failed to inspect URL");
      } finally {
        setEstimating(false);
      }
    }, 650);
    return () => clearTimeout(timer);
  }, [mode, urlInput, templateId, templateMode, preferredTemplateIds, depthMode, includeNleKit]);

  async function handleFetchTrendingTop5() {
    setTrendingLoading(true);
    setTrendingError(null);
    try {
      const st = await fetchTrendingTop5();
      setTrendingLoading(st.scanning);
      setTrendingProgressMsg(st.progress_msg || "Fetching YouTube channel feeds…");
      if (st.result) {
        setTrendingResult(st.result);
      }
      if (st.error) {
        setTrendingError(st.error);
      } else if (!st.scanning && st.result && st.result.picks.length === 0) {
        setTrendingError("No qualifying new trending videos found right now.");
      }
    } catch (err) {
      setTrendingLoading(false);
      setTrendingError(
        err instanceof Error ? err.message : "Failed to fetch trending YouTube videos"
      );
    }
  }

  async function handleUseTrendingVideo(vid: DiscoveredVideo) {
    const ytUrl = `https://www.youtube.com/watch?v=${vid.youtube_video_id}`;
    setSubmitError(null);
    setInsufficientCreditsMsg(null);
    setEstimateError(null);
    setEstimate(null);
    setSelectedFile(null);
    setMode("url");
    skipNextUrlDebounceRef.current = ytUrl;
    setUrlInput(ytUrl);
    setSelectedTrendingTitle(vid.title);

    composerRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });

    setEstimating(true);
    try {
      const res = await estimateUrlJob(ytUrl, {
        template_id: templateMode === "auto" ? "auto" : templateId,
        template_mode: templateMode,
        preferred_template_ids:
          templateMode === "auto_preferred" ? preferredTemplateIds : undefined,
        depth_mode: depthMode,
        include_nle_kit: includeNleKit,
      });
      setEstimate(res);
    } catch (err) {
      setEstimateError(err instanceof Error ? err.message : "Failed to probe YouTube URL");
    } finally {
      setEstimating(false);
    }
  }

  async function handleFileSelect(file: File | null) {
    setSubmitError(null);
    setInsufficientCreditsMsg(null);
    setEstimate(null);
    setEstimateError(null);

    if (!file) {
      setSelectedFile(null);
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(null);
      setEstimateError("File exceeds the 2 GB upload cap (HTTP 413). Please trim or compress first.");
      return;
    }
    setSelectedFile(file);
    setEstimating(true);
    try {
      const res = await estimateFileJob(file, {
        template_id: templateMode === "auto" ? "auto" : templateId,
        template_mode: templateMode,
        preferred_template_ids:
          templateMode === "auto_preferred" ? preferredTemplateIds : undefined,
        depth_mode: depthMode,
        include_nle_kit: includeNleKit,
      });
      setEstimate(res);
    } catch (err) {
      setEstimate(null);
      setEstimateError(err instanceof Error ? err.message : "Could not probe local video");
    } finally {
      setEstimating(false);
    }
  }

  async function handlePreviewDepthSingleFrame() {
    setPreviewingDepthFrame(true);
    setDepthFramePreviewMsg(null);
    setSubmitError(null);
    try {
      const res = await previewDepthSingleFrame({
        file: mode === "upload" ? selectedFile : null,
        url: mode === "url" ? urlInput.trim() : "",
        template_id: templateId,
        hero_text: "8 MONTHS",
        timestamp_sec: 2.0,
      });
      setDepthFramePreviewImg(res.image_base64);
      setDepthFramePreviewMsg(res.message);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "Could not generate 1-frame preview");
    } finally {
      setPreviewingDepthFrame(false);
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setSubmitError(null);
    setInsufficientCreditsMsg(null);

    const selectedKit = brandKits.find((k) => k.id === selectedBrandKitId);
    const mergedOverrides: Record<string, unknown> = {
      ...(selectedKit?.overrides || {}),
      depth_render_mode: depthRenderMode,
    };
    if (templateId === "monument_kumar_depth") {
      mergedOverrides.variant = templateVariant;
    }

    if (
      templateMode === "auto_preferred" &&
      (preferredTemplateIds.length < 2 || preferredTemplateIds.length > 4)
    ) {
      setSubmitError("Pick between 2 and 4 styles for Multi-Pick Auto mode.");
      return;
    }

    const opts = {
      target_clips: targetClips,
      max_duration_sec: Math.min(180, maxDurationSec),
      pacing_mode: pacingMode,
      stt_mode: sttMode,
      caption_preset: captionPreset,
      template_id: templateMode === "auto" ? "auto" : templateId,
      template_mode: templateMode,
      preferred_template_ids:
        templateMode === "auto_preferred" ? preferredTemplateIds : undefined,
      template_overrides: mergedOverrides,
      brand_kit_id: selectedBrandKitId || undefined,
      depth_mode: depthMode,
      include_nle_kit: includeNleKit,
      caption_script: captionScript,
      show_hook_banner: showHookBanner,
      enable_hook_reordering: enableHookReordering,
      enable_silence_trimming: enableSilenceTrimming,
      enable_audio_polish: enableAudioPolish,
      enable_dereverb: enableDereverb,
      enable_jumpcuts: enableJumpcuts,
      enable_dynamic_zooms: enableDynamicZooms,
      enable_sfx: enableSfx,
      music_bed: musicBed,
      enable_broll: enableBroll,
      custom_prompt: customPrompt.trim() || undefined,
      generate_episode_pack: generateEpisodePack,
      look_preset: lookPreset,
      look_accent_color: lookAccentColor.trim() || undefined,
      output_aspect: outputAspect,
      script_topic: scriptTopic.trim() || undefined,
      script_text: scriptText.trim() || undefined,
    };

    const isFacelessLook = ["explainer", "retro", "vox_collage"].includes(lookPreset);
    setSubmitting(true);
    setUploadProgress(null);

    try {
      let created: JobRecord;
      if (isFacelessLook && (scriptTopic.trim() || scriptText.trim()) && !selectedFile && !urlInput.trim()) {
        created = await createScriptJob(opts);
      } else if (mode === "url") {
        if (!urlInput.trim()) {
          setSubmitError("Paste a public YouTube URL first.");
          setSubmitting(false);
          return;
        }
        created = await createUrlJob(urlInput.trim(), opts);
      } else {
        if (!selectedFile) {
          setSubmitError("Choose an MP4 or MOV video to upload.");
          setSubmitting(false);
          return;
        }
        const r2Try = await uploadFileViaPresignedR2(selectedFile, (pct) => {
          setUploadProgress(pct);
        });
        if (r2Try.usedR2 && r2Try.object_key) {
          created = await createR2UploadJob(r2Try.object_key, selectedFile.name, opts);
        } else {
          created = await uploadVideoJob(selectedFile, opts, (pct) => {
            setUploadProgress(pct);
          });
        }
      }

      setUrlInput("");
      setSelectedFile(null);
      setEstimate(null);
      setUploadProgress(null);
      setJobs((prev) => [created, ...prev]);
      await refreshBilling();
      router.push(`/jobs/${created.id || created.job_id}`);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.isInsufficientCredits) {
          setInsufficientCreditsMsg(err.detail);
        } else if (err.isTooLarge) {
          setSubmitError("Upload exceeds 2 GB maximum file limit (HTTP 413).");
        } else {
          setSubmitError(err.detail);
        }
      } else {
        setSubmitError(err instanceof Error ? err.message : "Failed to start job");
      }
    } finally {
      setSubmitting(false);
      setUploadProgress(null);
    }
  }

  const userCredits = billing?.user?.credit_balance ?? 0;
  const planTier = (billing?.user?.plan_tier || "free").toLowerCase();
  const isProTier = planTier === "pro";

  useEffect(() => {
    if (!brollUserTouchedRef.current && billing?.user?.plan_tier) {
      setEnableBroll(planTier !== "free");
    }
  }, [planTier, billing?.user?.plan_tier]);
  const isDepthTemplate =
    (templateMode === "single" &&
      (templateId === "eclipse_depth" || templateId === "monument_kumar_depth")) ||
    (templateMode === "auto_preferred" &&
      (preferredTemplateIds.includes("eclipse_depth") ||
        preferredTemplateIds.includes("monument_kumar_depth"))) ||
    (templateMode === "auto" && planTier !== "free");
  const cantAfford = Boolean(estimate && !estimate.can_afford);
  const exceedsLimit = Boolean(estimate && estimate.exceeds_tier_limit);
  const tierIneligible = Boolean(estimate && estimate.tier_eligible === false);

  if (authLoading) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center text-sm text-[#5E5A53]">
        <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Loading studio…
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-6xl space-y-8 sm:space-y-10 px-3 sm:px-6 pt-5 sm:pt-8 pb-24 md:pb-16">
      {/* Studio Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="font-mono text-xs uppercase tracking-wider text-[#E54826] font-semibold">
            Creator Studio
          </p>
          <h1 className="mt-1 font-display text-2xl sm:text-3xl font-bold text-[#181715]">
            Turn a long video into ready-to-post clips
          </h1>
        </div>
        <div className="clay-well flex flex-wrap items-center gap-2 sm:gap-3 px-3.5 sm:px-4 py-2 text-xs">
          <span className="text-[#5E5A53]">Balance</span>
          <span className="flex items-center gap-1 font-mono font-bold tabular-nums text-[#181715]">
            <Zap className="h-3.5 w-3.5 text-[#168457] fill-[#168457]" />
            {userCredits} credits
          </span>
          <span className="text-[#181715]/20">|</span>
          <span className="font-mono text-[#5E5A53]">
            Tier:{" "}
            <strong className="uppercase text-[#181715]">
              {billing?.user?.plan_tier || "free"}
            </strong>
          </span>
        </div>
      </div>

      {/* Tactile Clay New Job Composer */}
      <form ref={composerRef} onSubmit={handleSubmit} className="clay-card p-4 sm:p-7 space-y-5 sm:space-y-6">
        {/* Segmented Mode Switch + Trending Top 5 Trigger */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="clay-well flex w-full sm:w-auto sm:inline-flex p-1">
            <button
              type="button"
              onClick={() => {
                setMode("upload");
                setEstimate(null);
                setEstimateError(null);
                setSubmitError(null);
                setSelectedTrendingTitle(null);
              }}
              className={`flex flex-1 sm:flex-none items-center justify-center gap-2 rounded-xl min-h-[44px] px-3 sm:px-4 py-2 text-xs font-semibold transition-all ${
                mode === "upload"
                  ? "bg-[#FCFBF8] text-[#181715] shadow-clay-sm"
                  : "text-[#5E5A53] hover:text-[#181715]"
              }`}
            >
              <UploadCloud className="h-3.5 w-3.5 text-[#E54826]" />
              <span className="truncate">Upload Video</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("url");
                setEstimate(null);
                setEstimateError(null);
                setSubmitError(null);
              }}
              className={`flex flex-1 sm:flex-none items-center justify-center gap-2 rounded-xl min-h-[44px] px-3 sm:px-4 py-2 text-xs font-semibold transition-all ${
                mode === "url"
                  ? "bg-[#FCFBF8] text-[#181715] shadow-clay-sm"
                  : "text-[#5E5A53] hover:text-[#181715]"
              }`}
            >
              <Link2 className="h-3.5 w-3.5 text-[#E54826]" />
              <span>YouTube URL</span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={trendingLoading}
              onClick={() => void handleFetchTrendingTop5()}
              className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-3.5 py-2 text-xs"
            >
              {trendingLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[#E54826]" />
              ) : (
                <Flame className="h-3.5 w-3.5 text-[#E54826]" />
              )}
              <span>{trendingLoading ? "Scanning YouTube…" : "Get Top 5 Trending"}</span>
            </button>

            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="clay-pill min-h-[44px] sm:min-h-0 px-3.5 py-1.5 text-xs font-medium text-[#5E5A53] hover:text-[#181715]"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span>Studio Polish</span>
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform ${showAdvanced ? "rotate-180" : ""}`}
              />
            </button>
          </div>
        </div>

        {/* Studio Polish Summary Chips when collapsed */}
        {!showAdvanced && (
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-[#5E5A53]">
            <span className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5 text-[#181715]">
              {targetClips} clips • ≤{maxDurationSec}s
            </span>
            {enableAudioPolish && (
              <span className="rounded-full bg-[#168457]/12 px-2.5 py-0.5 text-[#168457]">
                Audio Polish
              </span>
            )}
            {enableDynamicZooms && (
              <span className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5">
                1.07x Zooms
              </span>
            )}
            {enableSfx && (
              <span className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5">
                Cue SFX
              </span>
            )}
            {showHookBanner && (
              <span className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5">
                Hook Banner
              </span>
            )}
          </div>
        )}

        {/* Selected Trending Pick Confirmation Banner */}
        {selectedTrendingTitle && mode === "url" && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#168457]/25 bg-[#168457]/8 px-4 py-2.5 text-xs">
            <span className="font-medium text-[#181715]">
              Loaded trending video: <strong>{selectedTrendingTitle}</strong> — review cost below and click{" "}
              <strong>Generate Clips</strong> to start.
            </span>
            <button
              type="button"
              onClick={() => setSelectedTrendingTitle(null)}
              className="text-[#5E5A53] hover:text-[#181715]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Source Input */}
        {mode === "upload" ? (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const f = e.dataTransfer.files?.[0] ?? null;
              void handleFileSelect(f);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition-colors ${
              dragActive
                ? "border-[#E54826] bg-[#E54826]/5"
                : "border-[#181715]/15 bg-[#F5F2EB]/60 hover:border-[#181715]/30"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.mkv"
              className="hidden"
              onChange={(e) => void handleFileSelect(e.target.files?.[0] ?? null)}
            />
            <UploadCloud className="mx-auto h-9 w-9 text-[#E54826]" />
            {selectedFile ? (
              <div className="mt-3 space-y-1">
                <p className="font-display text-sm font-bold text-[#181715]">
                  {selectedFile.name}
                </p>
                <p className="font-mono text-xs text-[#5E5A53]">
                  {(selectedFile.size / (1024 * 1024)).toFixed(1)} MB • Click to swap file
                </p>
              </div>
            ) : (
              <div className="mt-3 space-y-1">
                <p className="font-display text-sm font-bold text-[#181715]">
                  Drop MP4 / MOV here or click to browse
                </p>
                <p className="text-xs text-[#5E5A53]">
                  Up to 2 GB • Automatically deletes raw source file after processing
                </p>
              </div>
            )}
          </div>
        ) : (
          <div className="space-y-2">
            <label className="block text-xs font-semibold text-[#181715]">
              Public YouTube Video URL
            </label>
            <div className="relative">
              <input
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="https://www.youtube.com/watch?v=..."
                className="w-full min-h-[44px] rounded-2xl border border-[#181715]/15 bg-[#FCFBF8] px-4 py-3.5 pr-28 text-base sm:text-sm text-[#181715] outline-none focus:border-[#E54826]"
              />
              {estimating && (
                <span className="absolute right-3.5 top-1/2 -translate-y-1/2 flex items-center gap-1.5 font-mono text-[11px] text-[#5E5A53]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[#E54826]" />
                  Checking…
                </span>
              )}
            </div>
            {ytPreview && (
              <div className="flex items-center gap-3 rounded-2xl border border-[#181715]/10 bg-[#F5F2EB] p-2.5 text-xs">
                <img
                  src={ytPreview.thumbnail_url}
                  alt={ytPreview.title || "YouTube thumbnail preview"}
                  className="h-12 w-20 rounded-xl object-cover shrink-0 border border-[#181715]/10"
                />
                <div className="min-w-0">
                  <p className="truncate font-semibold text-[#181715]">
                    {ytPreview.title || "YouTube Video Ready"}
                  </p>
                  {ytPreview.author_name && (
                    <p className="truncate text-[11px] text-[#5E5A53]">
                      {ytPreview.author_name}
                    </p>
                  )}
                </div>
              </div>
            )}
            {!workerConfigured && (
              <p className="rounded-xl border border-[#D97706]/30 bg-[#D97706]/10 px-3 py-2 text-[11px] text-[#92400E]">
                Note: This web app is not yet connected to a remote FastAPI / Modal GPU worker (
                <code className="font-mono">NEXT_PUBLIC_API_BASE</code>). YouTube metadata preview works, and once you connect your backend URL in Amplify, full video downloads &amp; renders run here too.
              </p>
            )}
          </div>
        )}

        {/* Look Preset Carousel */}
        <LookPresetCarousel
          looks={looks}
          selectedLookId={lookPreset}
          onSelectLook={(lid, defAcc) => {
            setLookPreset(lid);
            if (defAcc) setLookAccentColor(defAcc);
            if (lid === "explainer") setOutputAspect("1:1");
            else setOutputAspect("9:16");
          }}
          selectedAccentColor={lookAccentColor}
          onSelectAccentColor={setLookAccentColor}
        />

        {/* Faceless Topic / Script Drawer (shown automatically for explainer / retro / vox_collage) */}
        {["explainer", "retro", "vox_collage"].includes(lookPreset) && (
          <div className="clay-well p-4 space-y-2.5 border border-[#E54826]/25">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-bold text-[#181715]">
                Script / Topic Input ({lookPreset === "vox_collage" ? "Dual 9:16 + 16:9 · 4 cr" : "Faceless / Script · 2 cr"})
              </span>
              <select
                value={outputAspect}
                onChange={(e) => setOutputAspect(e.target.value as "9:16" | "1:1" | "16:9")}
                aria-label="Output Aspect"
                className="min-h-[44px] sm:min-h-0 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-2.5 py-1 text-base sm:text-xs text-[#181715]"
              >
                <option value="1:1">1:1 Square</option>
                <option value="9:16">9:16 Vertical</option>
                {lookPreset === "vox_collage" && <option value="16:9">16:9 + 9:16 Dual</option>}
              </select>
            </div>
            <input
              type="text"
              maxLength={400}
              value={scriptTopic}
              onChange={(e) => setScriptTopic(e.target.value)}
              placeholder="Topic or headline (e.g. How Cities Transformed Overnight)…"
              className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2 text-base sm:text-xs text-[#181715] outline-none focus:border-[#E54826]"
            />
            <textarea
              rows={3}
              maxLength={8000}
              value={scriptText}
              onChange={(e) => setScriptText(e.target.value)}
              placeholder="Optional narrator script lines (auto-segmented into animated beats)…"
              className="w-full rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2 text-base sm:text-xs text-[#181715] outline-none focus:border-[#E54826]"
            />
          </div>
        )}

        {/* Prompt-to-Clip Search & Episode Pack */}
        <div className="clay-well p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label className="text-xs font-semibold text-[#181715]">
              Prompt-to-Clip Search <span className="font-normal text-[#5E5A53]">(Optional — English or Hinglish)</span>
            </label>
            <label className="flex items-center gap-2 text-xs font-medium text-[#181715] cursor-pointer">
              <input
                type="checkbox"
                checked={generateEpisodePack}
                onChange={(e) => setGenerateEpisodePack(e.target.checked)}
                className="accent-[#E54826]"
              />
              Generate Episode Pack (Chapters, Show Notes, LinkedIn &amp; X)
            </label>
          </div>
          <input
            type="text"
            maxLength={300}
            value={customPrompt}
            onChange={(e) => setCustomPrompt(e.target.value)}
            placeholder="e.g. jab sir funding debate pe bolte hain, or find the 3 productivity mistakes..."
            className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2.5 text-base sm:text-xs text-[#181715] outline-none focus:border-[#E54826]"
          />
        </div>

        {/* Language Pills */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-[#181715]">
              Spoken Language &amp; Transcription
            </span>
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <span className="text-[#5E5A53]">Caption Script:</span>
              <button
                type="button"
                onClick={() => setCaptionScript("original")}
                className={`min-h-[44px] sm:min-h-0 rounded-full px-3 sm:px-2.5 py-1 sm:py-0.5 font-medium ${
                  captionScript === "original"
                    ? "bg-[#181715] text-[#FCFBF8]"
                    : "bg-[#EAE5DC] text-[#5E5A53]"
                }`}
              >
                Original
              </button>
              <button
                type="button"
                onClick={() => setCaptionScript("hinglish")}
                className={`min-h-[44px] sm:min-h-0 rounded-full px-3 sm:px-2.5 py-1 sm:py-0.5 font-medium ${
                  captionScript === "hinglish"
                    ? "bg-[#181715] text-[#FCFBF8]"
                    : "bg-[#EAE5DC] text-[#5E5A53]"
                }`}
              >
                Hinglish (Romanized)
              </button>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {LANGUAGE_PILLS.map((pill) => {
              const active = sttMode === pill.id;
              return (
                <button
                  key={pill.id}
                  type="button"
                  onClick={() => {
                    setSttMode(pill.id);
                    if (pill.id === "hinglish_pro") {
                      setCaptionScript("hinglish");
                    }
                  }}
                  className={`rounded-2xl border p-2.5 text-left transition-all ${
                    active
                      ? "border-[#E54826] bg-[#E54826]/8 shadow-clay-sm"
                      : "border-[#181715]/10 bg-[#F5F2EB]/70 hover:border-[#181715]/25"
                  }`}
                >
                  <p className="text-xs font-bold text-[#181715]">{pill.label}</p>
                  <p className="font-mono text-[10px] text-[#5E5A53]">{pill.hint}</p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Curated 10-Template Motion-Typography Picker (Auto Director / Multi-Pick / Single) */}
        <TemplatePickerGrid
          selectedTemplateId={templateId}
          onSelectTemplate={setTemplateId}
          templateMode={templateMode}
          onChangeTemplateMode={setTemplateMode}
          preferredTemplateIds={preferredTemplateIds}
          onChangePreferredTemplateIds={setPreferredTemplateIds}
          planTier={planTier}
          selectedVariant={templateVariant}
          onSelectVariant={setTemplateVariant}
        />

        {/* Brand Kit Selector (always accessible) & Depth / Pro NLE Controls */}
        <div className="clay-well p-4 space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5 sm:gap-3">
            <div className="flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-2.5 min-w-0 flex-1">
              <div className="flex items-center justify-between gap-2 sm:contents">
                <label
                  htmlFor="dashboard-brand-kit-select"
                  className="text-xs font-semibold text-[#181715] shrink-0"
                >
                  Brand Kit:
                </label>
                <Link
                  href="/brand-kit"
                  className="inline-flex sm:order-3 min-h-[44px] items-center rounded-xl border border-[#181715]/12 bg-[#FCFBF8] px-3 py-1.5 text-xs font-semibold text-[#E54826] hover:bg-[#EAE5DC]/60 shrink-0"
                >
                  {brandKits.length > 0 ? "Manage Kits & Fonts" : "+ Create Brand Kit"}
                </Link>
              </div>
              <select
                id="dashboard-brand-kit-select"
                value={selectedBrandKitId}
                onChange={(e) => setSelectedBrandKitId(e.target.value)}
                className="min-h-[44px] w-full sm:w-auto sm:min-w-[220px] sm:order-2 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-1.5 text-base sm:text-xs text-[#181715]"
                aria-label="Brand Kit"
              >
                <option value="">Default Template Brand</option>
                {brandKits.map((bk) => (
                  <option key={bk.id} value={bk.id}>
                    {bk.name}
                  </option>
                ))}
              </select>
            </div>

            {(isDepthTemplate || isProTier) && (
              <label className="flex min-h-[44px] items-center gap-2 text-xs font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeNleKit}
                  onChange={(e) => setIncludeNleKit(e.target.checked)}
                  className="h-4 w-4 accent-[#E54826]"
                />
                Batch Pro NLE Kits (2.0x Pro)
              </label>
            )}
          </div>

          {(isDepthTemplate || isProTier) && (
            <div className="flex flex-wrap items-center gap-2 text-xs pt-1 border-t border-[#181715]/8">
              <span className="font-semibold text-[#181715]">Depth Engine:</span>
              <button
                type="button"
                onClick={() => setDepthRenderMode("hero_only")}
                className={`min-h-[44px] sm:min-h-0 rounded-full px-3 py-1.5 sm:py-1 font-medium transition-colors ${
                  depthRenderMode === "hero_only"
                    ? "bg-[#181715] text-[#FCFBF8]"
                    : "bg-[#FCFBF8] text-[#5E5A53] border border-[#181715]/15"
                }`}
              >
                Hero Words Only (1.0x)
              </button>
              <button
                type="button"
                onClick={() => setDepthRenderMode("full_behind")}
                className={`min-h-[44px] sm:min-h-0 rounded-full px-3 py-1.5 sm:py-1 font-medium transition-colors ${
                  depthRenderMode === "full_behind"
                    ? "bg-[#181715] text-[#FCFBF8]"
                    : "bg-[#FCFBF8] text-[#5E5A53] border border-[#181715]/15"
                }`}
              >
                Full Behind (1.5x Pro)
              </button>
              <button
                type="button"
                onClick={() => setDepthRenderMode("front_only")}
                className={`min-h-[44px] sm:min-h-0 rounded-full px-3 py-1.5 sm:py-1 font-medium transition-colors ${
                  depthRenderMode === "front_only"
                    ? "bg-[#181715] text-[#FCFBF8]"
                    : "bg-[#FCFBF8] text-[#5E5A53] border border-[#181715]/15"
                }`}
              >
                Front Only
              </button>
            </div>
          )}

          {planTier === "free" && isDepthTemplate && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#D97706]/35 bg-[#D97706]/10 p-3 text-xs">
              <div className="space-y-0.5">
                <p className="font-bold text-[#181715]">
                  Depth templates require a Starter, Creator, or Pro pack for full 1080p MP4 export.
                </p>
                <p className="text-[#5E5A53]">
                  Try a free 1-frame portrait depth preview on your video before upgrading.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={previewingDepthFrame || (!selectedFile && !urlInput.trim())}
                  onClick={() => void handlePreviewDepthSingleFrame()}
                  className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-3 py-1.5 text-[11px] disabled:opacity-50"
                >
                  {previewingDepthFrame ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    "Preview 1 Frame Free"
                  )}
                </button>
                <Link href="/billing" className="clay-button clay-button-rec min-h-[44px] sm:min-h-0 px-3.5 py-1.5 text-[11px]">
                  Upgrade Plan
                </Link>
              </div>
            </div>
          )}

          {depthFramePreviewImg && (
            <div className="flex flex-wrap items-center gap-4 rounded-xl bg-[#171614] p-3 text-[#FCFBF8]">
              <img
                src={depthFramePreviewImg}
                alt="1-frame depth preview"
                className="h-36 w-20 rounded-lg object-cover border border-white/15"
              />
              <div className="space-y-1 text-xs">
                <p className="font-display font-bold text-[#FEF08A]">1-Frame Depth Preview</p>
                <p className="text-[#FCFBF8]/80">{depthFramePreviewMsg}</p>
              </div>
            </div>
          )}
        </div>

        {/* Collapsible Clip Settings */}
        {showAdvanced && (
          <div className="clay-well grid gap-4 p-4 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <label className="mb-1 block text-[11px] font-semibold text-[#5E5A53]">
                Target Clip Count
              </label>
              <select
                value={targetClips}
                onChange={(e) => setTargetClips(Number(e.target.value))}
                className="w-full min-h-[44px] sm:min-h-0 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 font-mono text-base sm:text-xs text-[#181715]"
              >
                {[3, 5, 7, 10].map((n) => (
                  <option key={n} value={n}>
                    {n} clips
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-semibold text-[#5E5A53]">
                Max Clip Length (≤ 180s)
              </label>
              <select
                value={maxDurationSec}
                onChange={(e) => setMaxDurationSec(Math.min(180, Number(e.target.value)))}
                className="w-full min-h-[44px] sm:min-h-0 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 font-mono text-base sm:text-xs text-[#181715]"
              >
                <option value={180}>Auto ≤ 3 min (180s)</option>
                <option value={59}>Under 1 min (59s)</option>
                <option value={90}>Up to 90s</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-semibold text-[#5E5A53]">
                Story Pacing Mode
              </label>
              <select
                value={pacingMode}
                onChange={(e) => setPacingMode(e.target.value as PacingMode)}
                className="w-full min-h-[44px] sm:min-h-0 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 text-base sm:text-xs text-[#181715]"
              >
                <option value="auto_complete">Auto Complete Arc</option>
                <option value="punchy">Punchy (Tighter)</option>
                <option value="deep_dive">Deep Dive (Longer Story)</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-semibold text-[#5E5A53]">
                Karaoke Style
              </label>
              <select
                value={captionPreset}
                onChange={(e) => setCaptionPreset(e.target.value as CaptionPreset)}
                className="w-full min-h-[44px] sm:min-h-0 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 text-base sm:text-xs text-[#181715]"
              >
                <option value="hormozi_yellow">Hormozi Bold Yellow</option>
                <option value="clean_minimal">Clean Minimal White</option>
                <option value="neon_pop">Neon Pop</option>
                <option value="podcast_split">Podcast Split Seam</option>
              </select>
            </div>

            <div className="sm:col-span-2 lg:col-span-4 flex flex-wrap gap-4 pt-1 text-xs">
              <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={showHookBanner}
                  onChange={(e) => setShowHookBanner(e.target.checked)}
                  className="accent-[#E54826]"
                />
                3.5s On-Screen Hook Banner
              </label>
              <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableHookReordering}
                  onChange={(e) => setEnableHookReordering(e.target.checked)}
                  className="accent-[#E54826]"
                />
                Reorder 3–5s Punchline to Start (Optional)
              </label>
              <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableAudioPolish}
                  onChange={(e) => setEnableAudioPolish(e.target.checked)}
                  className="accent-[#E54826]"
                />
                Studio Audio Polish (Denoise + -14 LUFS)
              </label>
              <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableDereverb}
                  onChange={(e) => setEnableDereverb(e.target.checked)}
                  className="accent-[#E54826]"
                />
                Room Dereverb / Echo Removal
              </label>
              <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableJumpcuts || enableSilenceTrimming}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setEnableJumpcuts(checked);
                    setEnableSilenceTrimming(checked);
                  }}
                  className="accent-[#E54826]"
                />
                Silero VAD Silence &amp; Filler Jump-Cuts
              </label>
            </div>

            {/* Wave 3 Polish FX & Semantic Stock B-Roll */}
            <div className="sm:col-span-2 lg:col-span-4 border-t border-[#181715]/10 pt-3 flex flex-wrap items-center gap-4 text-xs">
              <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableDynamicZooms}
                  onChange={(e) => setEnableDynamicZooms(e.target.checked)}
                  className="accent-[#E54826]"
                />
                Dynamic Zooms (1.07x)
              </label>
              <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableSfx}
                  onChange={(e) => setEnableSfx(e.target.checked)}
                  className="accent-[#E54826]"
                />
                Cue SFX
              </label>
              <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableBroll}
                  onChange={(e) => {
                    brollUserTouchedRef.current = true;
                    setEnableBroll(e.target.checked);
                  }}
                  className="accent-[#E54826]"
                />
                Smart Stock B-Roll
              </label>
              <label className="flex items-center gap-2 font-medium text-[#181715]">
                <span>Background Music:</span>
                <select
                  value={musicBed}
                  onChange={(e) => setMusicBed(e.target.value as MusicBedType)}
                  className="min-h-[44px] sm:min-h-0 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-2.5 py-1 text-base sm:text-xs text-[#181715]"
                >
                  <option value="none">Off</option>
                  <option value="auto">Auto Subtle</option>
                  <option value="lofi_podcast">Lo-Fi Podcast</option>
                  <option value="tech_minimal">Tech Minimal</option>
                  <option value="cinematic_tension">Cinematic</option>
                </select>
              </label>
            </div>
          </div>
        )}

        {/* Sticky Mobile Preflight Cost + Primary CTA */}
        <div className="sticky bottom-[calc(4.75rem+env(safe-area-inset-bottom))] md:static z-20 space-y-3 rounded-2xl bg-[#FCFBF8]/95 md:bg-transparent backdrop-blur-md md:backdrop-blur-none p-3 md:p-0 border border-[#181715]/10 md:border-0 shadow-clay-sm md:shadow-none">
          {/* Frosted-Glass Preflight Cost Strip */}
          {(estimating || estimate || estimateError) && (
            <div className="glass-hud rounded-2xl p-3 sm:p-4">
              {estimating ? (
                <div className="flex items-center gap-2 text-xs font-medium text-[#5E5A53]">
                  <Loader2 className="h-4 w-4 animate-spin text-[#E54826]" />
                  Probing duration &amp; calculating exact credit cost…
                </div>
              ) : estimateError ? (
                <div className="flex items-center gap-2 text-xs font-medium text-[#E54826]">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  <span>{estimateError}</span>
                </div>
              ) : estimate ? (
                <div className="flex flex-wrap items-center justify-between gap-3 sm:gap-4">
                  <div className="flex flex-wrap items-center gap-4 sm:gap-5 text-xs">
                    {estimate.source_title && (
                      <div className="max-w-[240px]">
                        <p className="text-[10px] font-mono uppercase text-[#5E5A53]">Source</p>
                        <p className="truncate font-semibold text-[#181715]">
                          {estimate.source_title}
                        </p>
                      </div>
                    )}
                    <div>
                      <p className="text-[10px] font-mono uppercase text-[#5E5A53]">Duration</p>
                      <p className="font-mono text-sm font-bold tabular-nums text-[#181715]">
                        {formatSec(estimate.duration_sec)}
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] font-mono uppercase text-[#5E5A53]">Credit Cost</p>
                      <p className="font-mono text-sm font-bold tabular-nums text-[#181715]">
                        {estimate.estimated_credits} credits
                        {estimate.multiplier && estimate.multiplier > 1 ? (
                          <span className="ml-1.5 rounded-full bg-[#E54826]/12 px-2 py-0.5 text-[10px] text-[#E54826]">
                            {estimate.multiplier}x
                          </span>
                        ) : null}
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] font-mono uppercase text-[#5E5A53]">Output Quality</p>
                      {estimate.will_watermark ? (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#D97706]/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#D97706]">
                          Free Watermark
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#168457]/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#168457]">
                          Clean 1080p HD
                        </span>
                      )}
                    </div>
                  </div>

                  {tierIneligible && estimate.ineligible_reason && (
                    <p className="font-mono text-xs font-semibold text-[#D97706]">
                      {estimate.ineligible_reason}
                    </p>
                  )}

                  {exceedsLimit && (
                    <p className="font-mono text-xs font-semibold text-[#E54826]">
                      Exceeds {estimate.max_allowed_minutes} min tier limit
                    </p>
                  )}
                </div>
              ) : null}
            </div>
          )}

          {/* Upload progress */}
          {uploadProgress !== null && (
            <div className="space-y-1.5">
              <div className="flex justify-between font-mono text-xs text-[#5E5A53]">
                <span>Uploading video…</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-[#EAE5DC]">
                <div
                  className="h-full bg-[#E54826] transition-all duration-150"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}

          {/* Errors & 402 Insufficient Credits Banner */}
          {insufficientCreditsMsg && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#D97706]/40 bg-[#D97706]/10 p-4 text-xs">
              <div className="flex items-start gap-2.5">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#D97706]" />
                <div>
                  <p className="font-bold text-[#181715]">Insufficient Credits</p>
                  <p className="text-[#5E5A53]">{insufficientCreditsMsg}</p>
                </div>
              </div>
              <Link
                href="/billing"
                className="clay-button clay-button-rec min-h-[44px] px-4 py-2 text-xs"
              >
                Top Up Credits
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          )}

          {submitError && (
            <div className="flex items-start gap-2 rounded-2xl border border-[#E54826]/30 bg-[#E54826]/10 p-3.5 text-xs text-[#E54826]">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{submitError}</span>
            </div>
          )}

          {/* Primary CTA */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="hidden sm:block text-xs text-[#5E5A53]">
              Credits are only consumed if at least 1 clip renders cleanly. Failed jobs
              auto-refund.
            </p>
            {tierIneligible ? (
              <Link
                href="/billing"
                className="clay-button clay-button-rec w-full sm:w-auto min-h-[44px] px-6 py-3 text-sm"
              >
                Upgrade to Unlock
                <ArrowRight className="h-4 w-4" />
              </Link>
            ) : cantAfford ? (
              <Link
                href="/billing"
                className="clay-button clay-button-rec w-full sm:w-auto min-h-[44px] px-6 py-3 text-sm"
              >
                Top Up Credits
                <ArrowRight className="h-4 w-4" />
              </Link>
            ) : (
              <button
                type="submit"
                disabled={submitting || exceedsLimit}
                className="clay-button clay-button-rec w-full sm:w-auto min-h-[44px] px-6 py-3 text-sm"
              >
                {submitting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Starting Pipeline…
                  </>
                ) : (
                  <>
                    <Film className="h-4 w-4" />
                    Generate Clips
                  </>
                )}
              </button>
            )}
          </div>
        </div>
      </form>

      {/* Trending Top 5 Discovery Preview Panel (Persists across page navigation) */}
      {(trendingLoading || trendingError || (trendingResult && trendingResult.picks.length > 0)) && (
        <section className="clay-card p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="font-mono text-[11px] uppercase tracking-wider text-[#E54826] font-semibold">
                Trending YouTube Discovery (Preview Only)
              </p>
              <h2 className="font-display text-lg font-bold text-[#181715]">
                {trendingLoading
                  ? "Scanning YouTube Channels & Trends…"
                  : `Top ${trendingResult?.picks.length ?? 0} Trending Picks`}
              </h2>
            </div>

            <div className="flex items-center gap-3 text-xs">
              {trendingResult && (
                <span className="font-mono text-[11px] text-[#5E5A53]">
                  Scanned {trendingResult.total_scanned} • Picked {trendingResult.selected_count}
                </span>
              )}
              {!trendingLoading && (
                <button
                  type="button"
                  onClick={() => {
                    setTrendingResult(null);
                    setTrendingError(null);
                    void dismissTrendingTop5().catch(() => {});
                  }}
                  className="clay-pill px-2.5 py-1 text-xs text-[#5E5A53] hover:text-[#181715]"
                >
                  <X className="h-3.5 w-3.5" />
                  Dismiss
                </button>
              )}
            </div>
          </div>

          {trendingLoading && (
            <div className="clay-well flex items-center gap-3 px-4 py-3 text-xs text-[#5E5A53]">
              <Loader2 className="h-4 w-4 animate-spin text-[#E54826]" />
              <span>
                {trendingProgressMsg || "Scanning YouTube in background…"} — feel free to browse Billing or Clips and come right back; results stay saved here.
              </span>
            </div>
          )}

          {trendingError && (
            <div className="flex items-center gap-2 rounded-2xl border border-[#D97706]/30 bg-[#D97706]/10 px-4 py-3 text-xs text-[#181715]">
              <AlertCircle className="h-4 w-4 shrink-0 text-[#D97706]" />
              <span>{trendingError}</span>
            </div>
          )}

          {trendingResult && trendingResult.picks.length > 0 && (
            <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
              {trendingResult.picks.map((vid) => {
                const ytUrl = `https://www.youtube.com/watch?v=${vid.youtube_video_id}`;
                return (
                  <div
                    key={vid.youtube_video_id}
                    className="clay-well flex flex-col justify-between overflow-hidden p-3 space-y-3"
                  >
                    <div className="space-y-2.5">
                      <div className="relative aspect-video overflow-hidden rounded-xl bg-[#171614]">
                        {vid.thumbnail_url ? (
                          <img
                            src={vid.thumbnail_url}
                            alt={vid.title}
                            className="h-full w-full object-cover"
                          />
                        ) : (
                          <div className="flex h-full items-center justify-center font-mono text-xs text-white/50">
                            YOUTUBE
                          </div>
                        )}
                        <span className="absolute left-2 top-2 rounded-full bg-[#171614]/85 px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-[#FCFBF8]">
                          {vid.category}
                        </span>
                        <span className="absolute right-2 top-2 rounded-full bg-[#FCFBF8]/95 px-2 py-0.5 font-mono text-[10px] font-bold tabular-nums text-[#181715]">
                          {formatSec(vid.duration_sec)}
                        </span>
                      </div>

                      <div className="space-y-1">
                        <h3 className="line-clamp-2 font-display text-sm font-bold text-[#181715]">
                          {vid.title}
                        </h3>
                        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-[#5E5A53]">
                          <span className="truncate max-w-[140px]">{vid.channel_name}</span>
                          <span>•</span>
                          <span className="inline-flex items-center gap-1 font-semibold text-[#168457]">
                            <TrendingUp className="h-3 w-3" />
                            {Math.round(vid.velocity_per_hr).toLocaleString()} v/hr
                          </span>
                          <span>•</span>
                          <span className="font-semibold text-[#D97706]">
                            {vid.outlier_multiplier.toFixed(1)}x
                          </span>
                        </div>
                        {vid.llm_clippability_reason && (
                          <p className="line-clamp-2 text-xs text-[#5E5A53]">
                            {vid.llm_clippability_reason}
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="flex items-center gap-2 pt-1">
                      <button
                        type="button"
                        onClick={() => void handleUseTrendingVideo(vid)}
                        className="clay-button clay-button-rec flex-1 py-2 text-xs"
                      >
                        Use This
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                      <a
                        href={ytUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="clay-button clay-button-paper px-3 py-2 text-xs"
                        title="Open video on YouTube"
                      >
                        <ExternalLink className="h-3.5 w-3.5" />
                      </a>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Jobs Queue & History */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="font-display text-xl font-bold text-[#181715]">
            Your Studio Jobs
          </h2>
          <span className="font-mono text-xs text-[#5E5A53]">
            {jobs.length} {jobs.length === 1 ? "job" : "jobs"}
          </span>
        </div>

        {loadingJobs ? (
          <div className="clay-card p-8 text-center text-sm text-[#5E5A53]">
            <Loader2 className="mx-auto mb-2 h-5 w-5 animate-spin text-[#E54826]" />
            Loading your jobs…
          </div>
        ) : jobs.length === 0 ? (
          <div className="clay-card p-10 text-center space-y-2">
            <Film className="mx-auto h-8 w-8 text-[#5E5A53]/60" />
            <p className="font-display text-base font-bold text-[#181715]">
              No jobs yet
            </p>
            <p className="text-xs text-[#5E5A53]">
              Upload a video or paste a YouTube link above to render your first Export
              Kit.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {jobs.map((job) => {
              const jid = job.id || job.job_id || "";
              const st = (job.status || "").toLowerCase();
              const isCompleted = st === "completed";
              const isFailed = st === "failed";
              const isActive = !isCompleted && !isFailed;
              const currentStep = stageIndex(job.stage, job.status);
              const pct = Math.min(100, Math.max(0, Math.round(job.progress || 0)));
              const exp = expiryBadge(job.expires_at, job.assets_expired);
              const titleText =
                job.source_title ||
                job.source_metadata?.source_title ||
                job.original_filename ||
                job.source_url ||
                job.source_value ||
                `Job ${jid}`;

              return (
                <Link
                  key={jid}
                  href={`/jobs/${jid}`}
                  className="clay-card block p-5 transition-transform hover:-translate-y-0.5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-display text-sm sm:text-base font-bold text-[#181715] truncate max-w-full sm:max-w-md">
                          {titleText}
                        </span>

                        {isCompleted && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-[#168457]/12 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#168457]">
                            <CheckCircle2 className="h-3 w-3" />
                            {job.clips.length} clips
                          </span>
                        )}
                        {isFailed && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-[#E54826]/12 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#E54826]">
                            Failed
                          </span>
                        )}
                        {isActive && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-[#D97706]/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold uppercase text-[#D97706]">
                            <Loader2 className="h-3 w-3 animate-spin" />
                            {job.status}
                          </span>
                        )}
                        {job.credits_refunded && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-[#168457]/12 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#168457]">
                            <RotateCcw className="h-3 w-3" />
                            Credits Refunded
                          </span>
                        )}
                        {exp && (
                          <span
                            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-mono text-[11px] font-medium ${
                              exp.urgent
                                ? "bg-[#E54826]/12 text-[#E54826]"
                                : "bg-[#EAE5DC] text-[#5E5A53]"
                            }`}
                          >
                            <Clock className="h-3 w-3" />
                            {exp.text}
                          </span>
                        )}
                      </div>

                      <p className="font-mono text-[11px] text-[#5E5A53]">
                        {jid} • {formatSec(job.source_duration_sec)} •{" "}
                        {job.credits_reserved ?? 0} cr •{" "}
                        {job.is_watermarked ? "Watermark" : "Clean HD"}
                        {!isActive && formatProcessDuration(job.created_at, job.updated_at)
                          ? ` • Took ${formatProcessDuration(job.created_at, job.updated_at)}`
                          : ""}
                      </p>

                      {isFailed && job.error && (
                        <p className="text-xs text-[#E54826] line-clamp-1 pt-0.5">
                          {job.error}
                        </p>
                      )}
                    </div>

                    <div className="flex items-center gap-2 text-xs font-semibold text-[#181715]">
                      <span>{isCompleted ? "Open Studio" : "Inspect"}</span>
                      <ArrowRight className="h-4 w-4 text-[#E54826]" />
                    </div>
                  </div>

                  {/* 5-Stage Progress Stepper */}
                  {isActive && (
                    <div className="mt-4 space-y-2 border-t border-[#181715]/8 pt-3.5">
                      <div className="grid grid-cols-5 gap-1.5">
                        {STAGE_STEPS.map((stStep, idx) => {
                          const done = idx < currentStep;
                          const curr = idx === currentStep;
                          return (
                            <div key={stStep.key} className="space-y-1">
                              <div
                                className={`h-1.5 rounded-full transition-colors ${
                                  done
                                    ? "bg-[#168457]"
                                    : curr
                                    ? "bg-[#E54826]"
                                    : "bg-[#EAE5DC]"
                                }`}
                              />
                              <p
                                className={`font-mono text-[9px] sm:text-[10px] truncate ${
                                  curr
                                    ? "font-bold text-[#181715]"
                                    : "text-[#5E5A53]"
                                }`}
                              >
                                {stStep.label}
                              </p>
                            </div>
                          );
                        })}
                      </div>
                      <p className="font-mono text-[11px] text-[#5E5A53]">
                        {job.message || job.stage} ({pct}%)
                      </p>
                    </div>
                  )}
                </Link>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
