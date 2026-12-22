"use client";

import { useEffect, useState } from "react";
import {
  CheckCircle2,
  Download,
  Image as ImageIcon,
  Layers,
  Loader2,
  Package,
  RefreshCw,
  Wand2,
} from "lucide-react";
import {
  fetchProtectedAssetUrl,
  generateAiClipThumbnail,
  getClipNleKitStatus,
  mediaUrl,
} from "@/lib/api";
import {
  AiThumbnailResponse,
  ClipSummary,
  NleKitStatusResponse,
} from "@/types/manifest";

const STYLE_PRESETS = [
  { id: "studio_contrast", label: "Studio Contrast" },
  { id: "podcast_bold", label: "Podcast Bold" },
  { id: "minimal_editorial", label: "Minimal Editorial" },
] as const;

function ProtectedThumbImage({
  src,
  alt,
  className,
}: {
  src: string;
  alt: string;
  className?: string;
}) {
  const [resolved, setResolved] = useState<string>("");

  useEffect(() => {
    if (!src) {
      setResolved("");
      return;
    }
    let active = true;
    let blobUrl: string | null = null;
    void fetchProtectedAssetUrl(src)
      .then((u) => {
        if (!active) {
          if (u.startsWith("blob:")) URL.revokeObjectURL(u);
          return;
        }
        if (u.startsWith("blob:")) blobUrl = u;
        setResolved(u);
      })
      .catch(() => {
        if (active) setResolved("");
      });
    return () => {
      active = false;
      if (blobUrl) URL.revokeObjectURL(blobUrl);
    };
  }, [src]);

  if (!resolved) {
    return (
      <div
        className={`flex items-center justify-center bg-[#23211E] text-[11px] font-mono text-[#FCFBF8]/60 ${
          className || ""
        }`}
      >
        Loading…
      </div>
    );
  }
  return <img src={resolved} alt={alt} className={className} />;
}

interface StudioExportPanelProps {
  jobId: string;
  clip: ClipSummary;
  planTier: string;
  isExpired: boolean;
  renderState: string;
  bakingHd: boolean;
  downloadingKey: string | null;
  nleStatus: NleKitStatusResponse | null;
  unlockingNle: boolean;
  onBakeHd: () => Promise<void>;
  onDownloadAsset: (asset: "video" | "thumb_text" | "thumb_clean") => Promise<void>;
  onDownloadZip: (includeNle?: boolean) => Promise<void>;
  onStartOrDownloadNle: () => Promise<void>;
  onRefreshClip: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function StudioExportPanel({
  jobId,
  clip,
  planTier,
  isExpired,
  renderState,
  bakingHd,
  downloadingKey,
  nleStatus,
  unlockingNle,
  onBakeHd,
  onDownloadAsset,
  onDownloadZip,
  onStartOrDownloadNle,
  onRefreshClip,
  onToast,
}: StudioExportPanelProps) {
  const [aspectRatio, setAspectRatio] = useState<"9:16" | "16:9">("9:16");
  const [stylePreset, setStylePreset] = useState<string>("studio_contrast");
  const [headlineText, setHeadlineText] = useState<string>(
    clip.thumbnail_text || clip.thumbnail?.thumbnail_text || ""
  );
  const [generatingAi, setGeneratingAi] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [latestAiResp, setLatestAiResp] = useState<AiThumbnailResponse | null>(null);
  const [downloadingAi, setDownloadingAi] = useState(false);

  useEffect(() => {
    setHeadlineText(clip.thumbnail_text || clip.thumbnail?.thumbnail_text || "");
    setLatestAiResp(null);
    setAiError(null);
  }, [clip.clip_id, clip.thumbnail_text, clip.thumbnail?.thumbnail_text]);

  const aiCount =
    latestAiResp?.ai_thumb_count ??
    latestAiResp?.ai_generation_count ??
    clip.ai_thumb_count ??
    clip.thumbnail?.ai_generation_count ??
    0;
  const aiLimit = latestAiResp?.ai_thumb_limit ?? clip.ai_thumb_limit ?? 3;
  const remaining = Math.max(0, aiLimit - aiCount);

  const ai9x16Url =
    latestAiResp?.thumbnail_ai_9x16_url ||
    clip.thumbnail_ai_9x16_url ||
    (latestAiResp?.aspect_ratio === "9:16" ? latestAiResp.image_url : "") ||
    "";
  const ai16x9Url =
    latestAiResp?.thumbnail_ai_16x9_url ||
    clip.thumbnail_ai_16x9_url ||
    (latestAiResp?.aspect_ratio === "16:9" ? latestAiResp.image_url : "") ||
    "";

  const activeAiPreviewUrl = aspectRatio === "16:9" ? ai16x9Url : ai9x16Url;
  const activeModelUsed =
    latestAiResp?.model_used ||
    clip.thumbnail?.ai_variants?.[clip.thumbnail.ai_variants.length - 1]?.model_used ||
    "";

  const cleanThumbUrl = mediaUrl(
    clip.preview_thumb_clean_url || clip.thumb_clean_url || clip.thumbnail_clean_url
  );
  const hookThumbUrl = mediaUrl(
    clip.preview_thumb_text_url || clip.thumb_text_url || clip.thumbnail_url
  );

  async function runAiCoverRequest(targetAspect: "9:16" | "16:9", regenerate: boolean) {
    if (isExpired) return;
    setGeneratingAi(true);
    setAiError(null);
    try {
      const res = await generateAiClipThumbnail(jobId, clip.clip_id, {
        aspect_ratio: targetAspect,
        style_preset: stylePreset,
        headline_text: headlineText.trim() || undefined,
        regenerate,
      });
      setLatestAiResp(res);
      await onRefreshClip();
      onToast(
        res.cached
          ? `Loaded cached ${targetAspect} AI Cover (${res.model_used}).`
          : `AI Cover ${targetAspect} ready (${res.model_used} · ${res.remaining_for_clip} left).`
      );
    } catch (err) {
      setAiError(err instanceof Error ? err.message : "AI Cover generation failed");
    } finally {
      setGeneratingAi(false);
    }
  }

  function handleAspectSwitch(nextAspect: "9:16" | "16:9") {
    setAspectRatio(nextAspect);
    const hasCachedForAspect = nextAspect === "16:9" ? Boolean(ai16x9Url) : Boolean(ai9x16Url);
    if (!hasCachedForAspect && aiCount > 0 && !generatingAi && !isExpired) {
      // Check free server cache if an AI cover already exists for this clip
      void runAiCoverRequest(nextAspect, false);
    }
  }

  async function handleDownloadAiCover() {
    if (!activeAiPreviewUrl) return;
    setDownloadingAi(true);
    try {
      const blobUrl = await fetchProtectedAssetUrl(activeAiPreviewUrl);
      if (!blobUrl) throw new Error("AI cover unavailable");
      const a = document.createElement("a");
      a.href = blobUrl;
      a.download = `${clip.clip_id}_ai_cover_${aspectRatio.replace(":", "x")}.jpg`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      if (blobUrl.startsWith("blob:")) {
        setTimeout(() => URL.revokeObjectURL(blobUrl), 4000);
      }
    } catch (err) {
      setAiError(err instanceof Error ? err.message : "Failed to download AI cover");
    } finally {
      setDownloadingAi(false);
    }
  }

  const effectiveBakeState = bakingHd ? "baking" : renderState || "preview_ready";
  const bakeButtonLabel =
    effectiveBakeState === "baking"
      ? "Baking HD MP4…"
      : effectiveBakeState === "baked_current"
        ? "Download HD MP4 — Up to Date"
        : effectiveBakeState === "dirty_layout"
          ? "Re-Bake Edits — Fast"
          : effectiveBakeState === "bake_failed"
            ? "Retry Bake HD MP4"
            : "Bake HD MP4";

  const nleProcessing = unlockingNle || nleStatus?.status === "processing";

  return (
    <div className="space-y-4">
      {/* 1. Render-State Aware Bake / Download Bar */}
      <div className="clay-well p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-bold text-[#181715]">HD Render &amp; Export</span>
          <span
            data-testid="render-state-badge"
            className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold ${
              effectiveBakeState === "baked_current"
                ? "bg-[#168457]/12 text-[#168457]"
                : effectiveBakeState === "dirty_layout"
                  ? "bg-[#D97706]/15 text-[#92400E]"
                  : effectiveBakeState === "bake_failed"
                    ? "bg-[#E54826]/12 text-[#E54826]"
                    : "bg-[#EAE5DC] text-[#5E5A53]"
            }`}
          >
            {effectiveBakeState}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={isExpired || effectiveBakeState === "baking" || downloadingKey !== null}
            onClick={() => {
              if (effectiveBakeState === "baked_current") {
                void onDownloadAsset("video");
              } else {
                void onBakeHd();
              }
            }}
            data-testid="render-state-bake-btn"
            className={`clay-button min-h-[44px] flex-1 sm:flex-none px-4 py-2.5 text-xs ${
              effectiveBakeState === "baked_current" ? "clay-button-paper" : "clay-button-rec"
            }`}
          >
            {effectiveBakeState === "baking" || downloadingKey === "video" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : effectiveBakeState === "baked_current" ? (
              <CheckCircle2 className="h-4 w-4 text-[#168457]" />
            ) : (
              <RefreshCw className="h-4 w-4" />
            )}
            <span>{bakeButtonLabel}</span>
          </button>

          {clip.rendered_16x9_url && !isExpired && (
            <a
              href={mediaUrl(clip.rendered_16x9_url)}
              download={`${clip.clip_id}_16x9.mp4`}
              className="clay-button clay-button-paper min-h-[44px] flex-1 sm:flex-none px-4 py-2.5 text-xs"
            >
              <Download className="h-4 w-4 text-[#1F5FA8]" />
              <span>16:9 YouTube MP4</span>
            </a>
          )}

          <button
            type="button"
            disabled={isExpired || downloadingKey !== null}
            onClick={() => void onDownloadZip(false)}
            className="clay-button clay-button-paper min-h-[44px] flex-1 sm:flex-none px-4 py-2.5 text-xs"
          >
            {downloadingKey === "zip" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Package className="h-4 w-4 text-[#E54826]" />
            )}
            Download Full Kit (.zip)
          </button>

          {planTier !== "free" && (
            <button
              type="button"
              disabled={isExpired || downloadingKey !== null || nleProcessing}
              onClick={() => void onStartOrDownloadNle()}
              data-testid="pro-nle-kit-btn"
              className="clay-button clay-button-paper min-h-[44px] flex-1 sm:flex-none px-4 py-2.5 text-xs border-[#E54826]/30"
            >
              {nleProcessing || downloadingKey === "nle_zip" ? (
                <Loader2 className="h-4 w-4 animate-spin text-[#E54826]" />
              ) : (
                <Layers className="h-4 w-4 text-[#E54826]" />
              )}
              <span>
                {nleProcessing
                  ? `NLE ${nleStatus?.progress_pct ?? 10}%…`
                  : clip.nle_unlocked
                    ? "Pro NLE Kit (.zip)"
                    : "Unlock Pro NLE Kit (+5 cr)"}
              </span>
            </button>
          )}
        </div>

        {/* Live Async NLE Kit Progress Bar */}
        {nleStatus && nleStatus.status === "processing" && (
          <div
            data-testid="nle-async-progress"
            className="rounded-xl border border-[#181715]/10 bg-[#FCFBF8] p-3 space-y-1.5"
          >
            <div className="flex items-center justify-between font-mono text-[11px]">
              <span className="font-semibold text-[#181715]">
                {nleStatus.message || "Building Pro NLE Kit…"}
              </span>
              <span className="font-bold text-[#E54826] tabular-nums">
                {nleStatus.progress_pct}%
              </span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-[#EAE5DC]">
              <div
                className="h-full bg-[#E54826] transition-all duration-300"
                style={{ width: `${Math.max(5, nleStatus.progress_pct)}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {/* 2. Covers Grid: Clean Photo + Hook Thumbnail */}
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="clay-well p-3.5 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] font-bold uppercase text-[#5E5A53]">
              Clean Photo
            </span>
            <button
              type="button"
              disabled={isExpired || !cleanThumbUrl || downloadingKey !== null}
              onClick={() => void onDownloadAsset("thumb_clean")}
              className="clay-pill min-h-[44px] sm:min-h-[36px] px-3 py-1 text-xs font-semibold text-[#181715] disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" />
              .jpg
            </button>
          </div>
          <div className="aspect-[9/16] max-h-52 mx-auto overflow-hidden rounded-xl bg-[#171614] border border-[#181715]/15">
            {cleanThumbUrl ? (
              <ProtectedThumbImage
                src={cleanThumbUrl}
                alt="Clean frame thumbnail"
                className="h-full w-full object-cover"
              />
            ) : (
              <div className="flex h-full items-center justify-center text-xs text-[#FCFBF8]/60">
                Clean photo unavailable
              </div>
            )}
          </div>
        </div>

        <div className="clay-well p-3.5 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] font-bold uppercase text-[#5E5A53]">
              Hook Thumbnail
            </span>
            <button
              type="button"
              disabled={isExpired || !hookThumbUrl || downloadingKey !== null}
              onClick={() => void onDownloadAsset("thumb_text")}
              className="clay-pill min-h-[44px] sm:min-h-[36px] px-3 py-1 text-xs font-semibold text-[#181715] disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" />
              .jpg
            </button>
          </div>
          <div className="aspect-[9/16] max-h-52 mx-auto overflow-hidden rounded-xl bg-[#171614] border border-[#181715]/15">
            {hookThumbUrl ? (
              <ProtectedThumbImage
                src={hookThumbUrl}
                alt="Hook text thumbnail"
                className="h-full w-full object-cover"
              />
            ) : (
              <div className="flex h-full items-center justify-center text-xs text-[#FCFBF8]/60">
                Hook thumb unavailable
              </div>
            )}
          </div>
        </div>
      </div>

      {/* 3. Dedicated AI Studio Cover Card (P1-7) */}
      <div
        data-testid="ai-studio-cover-card"
        className="clay-well p-4 space-y-3.5 border border-[#E54826]/20"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Wand2 className="h-4 w-4 text-[#E54826]" />
            <h3 className="font-display text-sm font-bold text-[#181715]">
              AI Studio Cover
            </h3>
            {activeModelUsed && (
              <span className="rounded-full bg-[#181715] px-2 py-0.5 font-mono text-[10px] font-semibold text-[#FCFBF8]">
                {activeModelUsed}
              </span>
            )}
          </div>

          {/* Aspect Ratio Pill Toggle */}
          <div className="inline-flex rounded-xl bg-[#FCFBF8] p-1 border border-[#181715]/10">
            {(
              [
                { id: "9:16", label: "9:16 Shorts" },
                { id: "16:9", label: "16:9 YouTube" },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => handleAspectSwitch(opt.id)}
                className={`min-h-[44px] sm:min-h-[32px] rounded-lg px-2.5 py-1 font-mono text-[11px] font-semibold transition-colors ${
                  aspectRatio === opt.id
                    ? "bg-[#181715] text-[#FCFBF8]"
                    : "text-[#5E5A53] hover:text-[#181715]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-2.5 sm:grid-cols-2">
          <div>
            <label
              htmlFor={`ai-preset-${clip.clip_id}`}
              className="mb-1 block font-mono text-[10px] font-semibold uppercase text-[#5E5A53]"
            >
              Style Preset
            </label>
            <select
              id={`ai-preset-${clip.clip_id}`}
              value={stylePreset}
              onChange={(e) => setStylePreset(e.target.value)}
              className="w-full min-h-[44px] sm:min-h-[38px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-1.5 text-base sm:text-xs text-[#181715]"
            >
              {STYLE_PRESETS.map((sp) => (
                <option key={sp.id} value={sp.id}>
                  {sp.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor={`ai-headline-${clip.clip_id}`}
              className="mb-1 block font-mono text-[10px] font-semibold uppercase text-[#5E5A53]"
            >
              Headline Text (2–4 words, EN/HI)
            </label>
            <input
              id={`ai-headline-${clip.clip_id}`}
              type="text"
              maxLength={60}
              value={headlineText}
              onChange={(e) => setHeadlineText(e.target.value)}
              placeholder="e.g. SHAADI JOKES or असली सच"
              className="w-full min-h-[44px] sm:min-h-[38px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-1.5 text-base sm:text-xs text-[#181715] outline-none focus:border-[#E54826]"
            />
          </div>
        </div>

        {activeAiPreviewUrl && (
          <div className="rounded-xl bg-[#171614] p-3 flex flex-col items-center gap-2">
            <div
              className={`overflow-hidden rounded-lg border border-white/15 bg-black ${
                aspectRatio === "16:9"
                  ? "w-full max-w-[320px] aspect-video"
                  : "w-40 aspect-[9/16]"
              }`}
            >
              <ProtectedThumbImage
                src={activeAiPreviewUrl}
                alt={`AI Studio Cover ${aspectRatio}`}
                className="h-full w-full object-cover"
              />
            </div>
          </div>
        )}

        {aiError && (
          <p className="rounded-xl bg-[#E54826]/10 px-3 py-2 text-xs font-medium text-[#E54826]">
            {aiError}
          </p>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={isExpired || generatingAi || (Boolean(activeAiPreviewUrl) && remaining <= 0)}
            onClick={() =>
              void runAiCoverRequest(aspectRatio, Boolean(activeAiPreviewUrl))
            }
            className="clay-button clay-button-rec min-h-[44px] flex-1 px-4 py-2 text-xs"
          >
            {generatingAi ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <ImageIcon className="h-4 w-4" />
            )}
            <span>
              {generatingAi
                ? "Generating AI Cover…"
                : activeAiPreviewUrl
                  ? `Regenerate (${aiCount}/${aiLimit})`
                  : "Generate AI Cover"}
            </span>
          </button>

          {activeAiPreviewUrl && (
            <button
              type="button"
              disabled={downloadingAi || isExpired}
              onClick={() => void handleDownloadAiCover()}
              className="clay-button clay-button-paper min-h-[44px] px-4 py-2 text-xs"
            >
              {downloadingAi ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Download className="h-4 w-4" />
              )}
              Download Cover (.jpg)
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
