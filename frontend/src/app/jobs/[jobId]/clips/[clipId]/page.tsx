"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  Check,
  CheckCircle2,
  Copy,
  Download,
  Eye,
  Image as ImageIcon,
  LayoutGrid,
  Loader2,
  Plus,
  RefreshCw,
  Sliders,
  Type,
  Volume2,
  X,
} from "lucide-react";
import {
  downloadExportKitZip,
  downloadSignedAsset,
  fetchProtectedAssetUrl,
  formatCopyForInstagram,
  formatCopyForYouTube,
  getClip,
  mediaUrl,
  updateClipManifestAndRerender,
  updateClipThumbnail,
} from "@/lib/api";
import { TemplatePickerGrid } from "@/components/TemplatePickerGrid";
import {
  CaptionPreset,
  ClipManifest,
  ClipSummary,
  LayoutType,
  PaneSpec,
} from "@/types/manifest";

const LAYOUT_OPTIONS: { value: LayoutType; label: string }[] = [
  { value: "TRACK", label: "TRACK (9:16 Active Speaker)" },
  { value: "SPLIT", label: "SPLIT (50/50 2-Speaker)" },
  { value: "SCREENCAST", label: "SCREENCAST (Slide + Speaker)" },
  { value: "GAMING", label: "GAMING (Facecam + Gameplay)" },
  { value: "WIDE_BLUR", label: "WIDE_BLUR (Wide + Blur BG)" },
];

const CAPTION_PRESETS: { value: CaptionPreset; label: string }[] = [
  { value: "hormozi_yellow", label: "Hormozi Bold Yellow" },
  { value: "clean_minimal", label: "Clean Minimal White" },
  { value: "neon_pop", label: "Neon Pop" },
  { value: "podcast_split", label: "Podcast Split Seam" },
];

function AuthProtectedImage({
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
    let active = true;
    let objectUrl: string | null = null;
    void fetchProtectedAssetUrl(src)
      .then((u) => {
        if (!active) {
          if (u.startsWith("blob:")) URL.revokeObjectURL(u);
          return;
        }
        if (u.startsWith("blob:")) objectUrl = u;
        setResolved(u);
      })
      .catch(() => {
        if (active) setResolved("");
      });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [src]);

  if (!resolved) {
    return <div className={`bg-[#23211E] animate-pulse ${className || ""}`} />;
  }
  return <img src={resolved} alt={alt} className={className} />;
}

export default function ClipEditorPage() {
  const params = useParams<{ jobId: string; clipId: string }>();
  const { jobId, clipId } = params;

  const [clip, setClip] = useState<ClipSummary | null>(null);
  const [manifest, setManifest] = useState<ClipManifest | null>(null);
  const [selectedShotIdx, setSelectedShotIdx] = useState(0);
  const [activeTab, setActiveTab] = useState<"framing" | "captions" | "thumbnail" | "audio">("framing");
  const [previewMode, setPreviewMode] = useState<"rendered" | "framing" | "thumbnail">("rendered");
  const [showSafeZone, setShowSafeZone] = useState(true);
  const [showIgGridCrop, setShowIgGridCrop] = useState(true);
  const [saving, setSaving] = useState(false);
  const [savingThumb, setSavingThumb] = useState(false);
  const [copiedPlatform, setCopiedPlatform] = useState<string | null>(null);
  const [newIgTag, setNewIgTag] = useState("");
  const [newYtTag, setNewYtTag] = useState("");
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [originalWords, setOriginalWords] = useState<ClipManifest["captions"]["words"]>([]);
  const [dragPaneKey, setDragPaneKey] = useState<string | null>(null);
  const dragOriginRef = useRef<{
    mouseX: number;
    mouseY: number;
    box: [number, number, number, number];
  } | null>(null);
  const canvasBoxRef = useRef<HTMLDivElement | null>(null);

  const load = useCallback(async () => {
    const data = await getClip(jobId, clipId);
    setClip(data);
    if (data.manifest) {
      setManifest(structuredClone(data.manifest));
      setOriginalWords(structuredClone(data.manifest.captions.words));
    }
  }, [jobId, clipId]);

  useEffect(() => {
    load();
  }, [load]);

  const activeShot = manifest?.shots[selectedShotIdx] ?? manifest?.shots[0] ?? null;

  function updateShotLayout(newLayout: LayoutType) {
    if (!manifest || !activeShot) return;
    const srcW = manifest.source_video.width;
    const srcH = manifest.source_video.height;

    const updatedShots = manifest.shots.map((s, idx) => {
      if (idx !== selectedShotIdx) return s;
      let nextPanes = structuredClone(s.panes) as Record<string, PaneSpec | null | undefined>;
      if (newLayout === "SPLIT" || newLayout === "SCREENCAST" || newLayout === "GAMING") {
        const pw = Math.min(srcW, Math.round((srcH * 1080) / 960));
        const ph = srcH;
        const leftX = Math.max(0, Math.round(srcW * 0.25 - pw / 2));
        const rightX = Math.max(0, Math.min(srcW - pw, Math.round(srcW * 0.75 - pw / 2)));
        if (!nextPanes.top) {
          nextPanes.top = {
            mode: "STATIONARY",
            crop_box: [leftX, 0, Math.min(srcW, leftX + pw), ph],
            keyframes: [],
          };
        }
        if (!nextPanes.bottom) {
          nextPanes.bottom = {
            mode: "STATIONARY",
            crop_box: [rightX, 0, Math.min(srcW, rightX + pw), ph],
            keyframes: [],
          };
        }
        return {
          ...s,
          layout: newLayout,
          panes: { top: nextPanes.top, bottom: nextPanes.bottom },
          caption_y: newLayout === "SPLIT" ? 960 : 1150,
        };
      }
      if (!nextPanes.main) {
        const cw = Math.min(srcW, Math.round((srcH * 9) / 16));
        const x1 = Math.max(0, Math.round((srcW - cw) / 2));
        nextPanes = {
          main: {
            mode: "STATIONARY",
            crop_box:
              newLayout === "WIDE_BLUR" ? [0, 0, srcW, srcH] : [x1, 0, x1 + cw, srcH],
            keyframes: [],
          },
        };
      }
      return {
        ...s,
        layout: newLayout,
        panes: { main: nextPanes.main },
        caption_y: 1150,
      };
    });

    setManifest({ ...manifest, shots: updatedShots });
  }

  function updatePaneCrop(paneKey: string, coordIdx: number, value: number) {
    if (!manifest || !activeShot) return;
    const updatedShots = manifest.shots.map((s, idx) => {
      if (idx !== selectedShotIdx) return s;
      const pane = s.panes[paneKey];
      if (!pane) return s;
      const nextBox = [...pane.crop_box] as [number, number, number, number];
      nextBox[coordIdx] = Math.max(0, Math.round(value));
      return {
        ...s,
        panes: {
          ...s.panes,
          [paneKey]: { ...pane, mode: "STATIONARY" as const, crop_box: nextBox, keyframes: [] },
        },
      };
    });
    setManifest({ ...manifest, shots: updatedShots });
  }

  function startPaneDrag(paneKey: string, e: React.MouseEvent) {
    const pane = activeShot?.panes[paneKey];
    if (!activeShot || !pane) return;
    e.preventDefault();
    setDragPaneKey(paneKey);
    dragOriginRef.current = {
      mouseX: e.clientX,
      mouseY: e.clientY,
      box: [...pane.crop_box] as [number, number, number, number],
    };
  }

  function onCanvasMouseMove(e: React.MouseEvent) {
    if (!dragPaneKey || !dragOriginRef.current || !manifest || !activeShot || !canvasBoxRef.current)
      return;
    const rect = canvasBoxRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const scaleX = manifest.source_video.width / rect.width;
    const scaleY = manifest.source_video.height / rect.height;
    const dx = Math.round((e.clientX - dragOriginRef.current.mouseX) * scaleX);
    const dy = Math.round((e.clientY - dragOriginRef.current.mouseY) * scaleY);

    const [ox1, oy1, ox2, oy2] = dragOriginRef.current.box;
    const bw = ox2 - ox1;
    const bh = oy2 - oy1;
    const nx1 = Math.max(0, Math.min(manifest.source_video.width - bw, ox1 + dx));
    const ny1 = Math.max(0, Math.min(manifest.source_video.height - bh, oy1 + dy));

    const updatedShots = manifest.shots.map((s, idx) => {
      if (idx !== selectedShotIdx) return s;
      const pane = s.panes[dragPaneKey];
      if (!pane) return s;
      return {
        ...s,
        panes: {
          ...s.panes,
          [dragPaneKey]: {
            ...pane,
            mode: "STATIONARY" as const,
            crop_box: [nx1, ny1, nx1 + bw, ny1 + bh] as [number, number, number, number],
            keyframes: [],
          },
        },
      };
    });
    setManifest({ ...manifest, shots: updatedShots });
  }

  function endPaneDrag() {
    setDragPaneKey(null);
    dragOriginRef.current = null;
  }

  async function handleSaveAndRerender() {
    if (!manifest) return;
    setSaving(true);
    setStatusNote(null);
    try {
      const res = await updateClipManifestAndRerender(jobId, clipId, manifest, true);
      await load();
      setStatusNote(`Re-rendered v${res.render_version} from manifest.json`);
      setPreviewMode("rendered");
    } catch (err) {
      setStatusNote(err instanceof Error ? err.message : "Re-render failed");
    } finally {
      setSaving(false);
    }
  }

  async function handleThumbnailUpdate(patch?: {
    active_candidate_index?: number;
    show_text_overlay?: boolean;
    thumbnail_text?: string;
  }) {
    if (!manifest) return;
    setSavingThumb(true);
    setStatusNote(null);
    const nextIdx = patch?.active_candidate_index ?? manifest.thumbnail?.active_candidate_index ?? 1;
    const nextOverlay = patch?.show_text_overlay ?? manifest.thumbnail?.show_text_overlay ?? true;
    const nextText = patch?.thumbnail_text ?? manifest.thumbnail?.thumbnail_text ?? "";
    try {
      await updateClipThumbnail(jobId, clipId, {
        active_candidate_index: nextIdx,
        show_text_overlay: nextOverlay,
        thumbnail_text: nextText,
      });
      await load();
      setStatusNote("Thumbnail regenerated (<300ms)");
      setPreviewMode("thumbnail");
    } catch (err) {
      setStatusNote(err instanceof Error ? err.message : "Thumbnail update failed");
    } finally {
      setSavingThumb(false);
    }
  }

  function addHashtag(platform: "ig" | "yt", raw: string) {
    if (!manifest) return;
    const clean = raw.trim().replace(/\s+/g, "");
    if (!clean) return;
    const formatted = clean.startsWith("#") ? clean : `#${clean}`;
    if (platform === "ig") {
      const prev = manifest.ig_hashtags || [];
      if (!prev.includes(formatted) && prev.length < 5) {
        setManifest({ ...manifest, ig_hashtags: [...prev, formatted] });
      }
      setNewIgTag("");
    } else {
      const prev = manifest.yt_hashtags || [];
      if (!prev.includes(formatted) && prev.length < 5) {
        setManifest({ ...manifest, yt_hashtags: [...prev, formatted] });
      }
      setNewYtTag("");
    }
  }

  function copyPlatformText(key: string, text: string) {
    navigator.clipboard.writeText(text);
    setCopiedPlatform(key);
    setTimeout(() => setCopiedPlatform(null), 1500);
  }

  if (!clip || !manifest) {
    return (
      <div className="flex items-center gap-2 py-12 text-sm text-[#5E5A53]">
        <Loader2 className="h-4 w-4 animate-spin" /> Loading Clip Editor...
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#181715]/10 bg-[#FCFBF8] px-4 py-3">
        <div className="flex items-center gap-3">
          <Link
            href={`/jobs/${jobId}`}
            className="inline-flex items-center gap-1 rounded-md border border-[#181715]/15 bg-[#EAE5DC] px-2.5 py-1.5 text-xs text-[#181715] hover:bg-[#EAE5DC]"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Gallery
          </Link>
          <div>
            <h1 className="text-sm font-semibold text-white">
              {manifest.hook_title || clipId}
            </h1>
            <p className="text-[11px] text-[#5E5A53]">
              {clipId} • Render v{clip.render_version} • {manifest.arc_type || "insight"} • YT{" "}
              {manifest.yt_shorts_score ?? manifest.virality_score} / IG{" "}
              {manifest.ig_reels_score ?? manifest.virality_score}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {statusNote && (
            <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" /> {statusNote}
            </span>
          )}
          <button
            type="button"
            onClick={() => downloadExportKitZip(jobId, clipId, `${jobId}_${clipId}`)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#181715]/15 bg-[#EAE5DC] px-3 py-2 text-xs font-medium text-[#181715] hover:bg-[#EAE5DC]"
          >
            <Download className="h-3.5 w-3.5" /> Export Kit (.zip)
          </button>
          <button
            type="button"
            onClick={() =>
              void downloadSignedAsset(jobId, clipId, "video", `${jobId}_${clipId}.mp4`)
            }
            className="clay-button clay-button-paper px-3 py-2 text-xs"
          >
            <Download className="h-3.5 w-3.5" /> Export MP4
          </button>
          <button
            type="button"
            onClick={handleSaveAndRerender}
            disabled={saving}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#E54826] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#D23E1D] disabled:opacity-50"
          >
            {saving ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            {saving ? "Re-rendering..." : "Re-Render Clip"}
          </button>
        </div>
      </div>

      {/* Main Editor Grid */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left/Center: Preview & Shot Timeline */}
        <div className="space-y-4 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex rounded-lg border border-[#181715]/10 bg-[#FCFBF8] p-1 text-xs">
              <button
                type="button"
                onClick={() => setPreviewMode("rendered")}
                className={`rounded-md px-3 py-1.5 font-medium ${
                  previewMode === "rendered" ? "bg-[#E54826] text-white" : "text-[#5E5A53]"
                }`}
              >
                9:16 Rendered Output
              </button>
              <button
                type="button"
                onClick={() => setPreviewMode("framing")}
                className={`rounded-md px-3 py-1.5 font-medium ${
                  previewMode === "framing" ? "bg-[#E54826] text-white" : "text-[#5E5A53]"
                }`}
              >
                Source Framing Crop Boxes
              </button>
              <button
                type="button"
                onClick={() => setPreviewMode("thumbnail")}
                className={`rounded-md px-3 py-1.5 font-medium ${
                  previewMode === "thumbnail" ? "bg-[#E54826] text-white" : "text-[#5E5A53]"
                }`}
              >
                9:16 Thumbnail
              </button>
            </div>

            {previewMode === "rendered" && (
              <button
                type="button"
                onClick={() => setShowSafeZone((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs ${
                  showSafeZone
                    ? "border-amber-500/40 bg-amber-500/10 text-amber-300"
                    : "border-[#181715]/15 bg-[#FCFBF8] text-[#5E5A53]"
                }`}
              >
                <Eye className="h-3.5 w-3.5" />
                2026 Safe Zone Overlay
              </button>
            )}
            {previewMode === "thumbnail" && (
              <button
                type="button"
                onClick={() => setShowIgGridCrop((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs ${
                  showIgGridCrop
                    ? "border-fuchsia-500/40 bg-fuchsia-500/10 text-fuchsia-300"
                    : "border-[#181715]/15 bg-[#FCFBF8] text-[#5E5A53]"
                }`}
              >
                <Eye className="h-3.5 w-3.5" />
                3:4 IG Grid Crop
              </button>
            )}
          </div>

          <div className="flex justify-center rounded-2xl border border-[#181715]/15 bg-[#171614] p-4">
            {previewMode === "thumbnail" ? (
              <div className="relative aspect-[9/16] h-[540px] overflow-hidden rounded-xl border border-[#181715]/10 bg-black">
                {(clip.preview_thumb_text_url || clip.thumb_text_url || clip.thumbnail_url) ? (
                  <img
                    src={mediaUrl(
                      clip.preview_thumb_text_url || clip.thumb_text_url || clip.thumbnail_url
                    )}
                    alt="Vertical thumbnail preview"
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <div className="flex h-full items-center justify-center text-xs text-[#5E5A53]">
                    No thumbnail generated yet
                  </div>
                )}
                {showIgGridCrop && (
                  <div className="pointer-events-none absolute inset-0">
                    {/* Top 240/1920 = 12.5% */}
                    <div className="absolute inset-x-0 top-0 h-[12.5%] border-b border-dashed border-fuchsia-400/80 bg-black/55" />
                    {/* Bottom 240/1920 = 12.5% */}
                    <div className="absolute inset-x-0 bottom-0 h-[12.5%] border-t border-dashed border-fuchsia-400/80 bg-black/55" />
                    {/* Inner 3:4 & X safe box (x: 80..1000 => 7.4%..92.6%, y: 240..1680) */}
                    <div className="absolute inset-x-[7.4%] inset-y-[12.5%] border border-emerald-400/70">
                      <span className="inline-block bg-black/80 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
                        3:4 IG Grid Safe Box (80..1000 x 240..1680)
                      </span>
                    </div>
                  </div>
                )}
              </div>
            ) : previewMode === "rendered" ? (
              <div className="relative aspect-[9/16] h-[540px] overflow-hidden rounded-xl border border-[#181715]/10 bg-black">
                <video
                  key={clip.preview_video_url || clip.video_url}
                  src={mediaUrl(clip.preview_video_url || clip.video_url)}
                  controls
                  playsInline
                  className="h-full w-full object-contain"
                />
                {showSafeZone && (
                  <div className="pointer-events-none absolute inset-0">
                    {/* Top danger zone (<288 / 1920 = 15%) */}
                    <div className="absolute inset-x-0 top-0 h-[15%] border-b border-dashed border-rose-500/60 bg-rose-500/10" />
                    {/* Bottom danger zone (>1248 / 1920 = 65%) */}
                    <div className="absolute inset-x-0 bottom-0 h-[35%] border-t border-dashed border-rose-500/60 bg-rose-500/10" />
                    {/* Right TikTok action column (>780 / 1080 = 72.2%) */}
                    <div className="absolute bottom-[34%] right-0 top-[43.75%] w-[27.8%] border-l border-dashed border-amber-400/70 bg-amber-400/10" />
                  </div>
                )}
              </div>
            ) : (
              <div
                ref={canvasBoxRef}
                onMouseMove={onCanvasMouseMove}
                onMouseUp={endPaneDrag}
                onMouseLeave={endPaneDrag}
                className="relative w-full max-w-2xl select-none overflow-hidden rounded-xl border border-[#181715]/10 bg-black"
                style={{
                  aspectRatio: `${manifest.source_video.width} / ${manifest.source_video.height}`,
                }}
              >
                <video
                  src={mediaUrl(clip.preview_source_url || clip.source_url)}
                  controls
                  playsInline
                  className="h-full w-full object-contain"
                />
                {activeShot &&
                  Object.entries(activeShot.panes).map(([key, pane], idx) => {
                    if (!pane) return null;
                    const [x1, y1, x2, y2] = pane.crop_box;
                    const leftPct = (x1 / manifest.source_video.width) * 100;
                    const topPct = (y1 / manifest.source_video.height) * 100;
                    const widthPct = ((x2 - x1) / manifest.source_video.width) * 100;
                    const heightPct = ((y2 - y1) / manifest.source_video.height) * 100;
                    const color =
                      idx === 0
                        ? "border-[#E54826] bg-[#E54826]/15"
                        : "border-emerald-400 bg-emerald-500/15";

                    return (
                      <div
                        key={key}
                        onMouseDown={(e) => startPaneDrag(key, e)}
                        style={{
                          left: `${leftPct}%`,
                          top: `${topPct}%`,
                          width: `${widthPct}%`,
                          height: `${heightPct}%`,
                        }}
                        className={`absolute cursor-move border-2 ${color}`}
                        title={`Drag ${key} crop box`}
                      >
                        <span className="inline-block bg-black/80 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
                          {key} ({pane.mode})
                        </span>
                      </div>
                    );
                  })}
              </div>
            )}
          </div>

          {/* Shot Selector Bar */}
          <div className="rounded-xl border border-[#181715]/10 bg-[#FCFBF8] p-3">
            <div className="mb-2 text-xs font-medium text-[#5E5A53]">
              Detected Shots (Cut-Snap Boundaries)
            </div>
            <div className="flex flex-wrap gap-2">
              {manifest.shots.map((shot, idx) => (
                <button
                  key={shot.shot_id}
                  type="button"
                  onClick={() => setSelectedShotIdx(idx)}
                  className={`rounded-lg border px-3 py-1.5 text-left text-xs transition ${
                    idx === selectedShotIdx
                      ? "border-[#E54826] bg-[#E54826]/12 text-[#181715]"
                      : "border-[#181715]/10 bg-[#EAE5DC]/70 text-[#5E5A53] hover:border-[#181715]/15"
                  }`}
                >
                  <div className="font-semibold">
                    {shot.shot_id} • {shot.layout}
                  </div>
                  <div className="text-[10px] text-[#5E5A53]">
                    {shot.start.toFixed(1)}s – {shot.end.toFixed(1)}s
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right Inspector Panel */}
        <div className="flex flex-col rounded-2xl border border-[#181715]/10 bg-[#FCFBF8] lg:col-span-5">
          <div className="grid grid-cols-4 border-b border-[#181715]/10 text-xs font-medium">
            <button
              type="button"
              onClick={() => setActiveTab("framing")}
              className={`flex items-center justify-center gap-1 py-3 ${
                activeTab === "framing"
                  ? "border-b-2 border-[#E54826] text-white"
                  : "text-[#5E5A53] hover:text-white"
              }`}
            >
              <LayoutGrid className="h-3.5 w-3.5" /> Framing
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("captions")}
              className={`flex items-center justify-center gap-1 py-3 ${
                activeTab === "captions"
                  ? "border-b-2 border-[#E54826] text-white"
                  : "text-[#5E5A53] hover:text-white"
              }`}
            >
              <Type className="h-3.5 w-3.5" /> Captions
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveTab("thumbnail");
                setPreviewMode("thumbnail");
              }}
              className={`flex items-center justify-center gap-1 py-3 ${
                activeTab === "thumbnail"
                  ? "border-b-2 border-[#E54826] text-white"
                  : "text-[#5E5A53] hover:text-white"
              }`}
            >
              <ImageIcon className="h-3.5 w-3.5" /> Thumbnail
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("audio")}
              className={`flex items-center justify-center gap-1 py-3 ${
                activeTab === "audio"
                  ? "border-b-2 border-[#E54826] text-white"
                  : "text-[#5E5A53] hover:text-white"
              }`}
            >
              <Sliders className="h-3.5 w-3.5" /> Audio
            </button>
          </div>

          <div className="flex-1 space-y-5 overflow-y-auto p-5">
            {activeTab === "framing" && activeShot && (
              <>
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-[#181715]">
                    Shot Layout ({activeShot.shot_id})
                  </label>
                  <select
                    value={activeShot.layout}
                    onChange={(e) => updateShotLayout(e.target.value as LayoutType)}
                    className="w-full rounded-lg border border-[#181715]/15 bg-[#EAE5DC]/70 px-3 py-2 text-xs text-[#181715]"
                  >
                    {LAYOUT_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="space-y-1.5">
                  <label className="flex justify-between text-xs font-medium text-[#181715]">
                    <span>Caption Safe-Zone Y</span>
                    <span>{activeShot.caption_y}px</span>
                  </label>
                  <input
                    type="range"
                    min={288}
                    max={1248}
                    value={activeShot.caption_y}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setManifest({
                        ...manifest,
                        shots: manifest.shots.map((s, idx) =>
                          idx === selectedShotIdx ? { ...s, caption_y: val } : s
                        ),
                      });
                    }}
                    className="w-full accent-[#E54826]"
                  />
                </div>

                {Object.entries(activeShot.panes).map(([paneKey, pane]) =>
                  pane ? (
                    <div
                      key={paneKey}
                      className="space-y-2 rounded-xl border border-[#181715]/10 bg-[#EAE5DC]/70 p-3"
                    >
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold uppercase text-[#181715]">{paneKey} Pane</span>
                        <span className="text-[#5E5A53]">{pane.mode}</span>
                      </div>
                      <div className="grid grid-cols-4 gap-2 text-xs">
                        {["x1", "y1", "x2", "y2"].map((lbl, cIdx) => (
                          <label key={lbl} className="space-y-1">
                            <span className="block text-[10px] text-[#5E5A53]">{lbl}</span>
                            <input
                              type="number"
                              value={pane.crop_box[cIdx]}
                              onChange={(e) => updatePaneCrop(paneKey, cIdx, Number(e.target.value))}
                              className="w-full rounded border border-[#181715]/15 bg-[#FCFBF8] px-2 py-1 text-xs text-[#181715]"
                            />
                          </label>
                        ))}
                      </div>
                    </div>
                  ) : null
                )}
              </>
            )}

            {activeTab === "captions" && (
              <>
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-[#181715]">Burn Karaoke Captions</label>
                  <input
                    type="checkbox"
                    checked={manifest.captions.enabled}
                    onChange={(e) =>
                      setManifest({
                        ...manifest,
                        captions: { ...manifest.captions, enabled: e.target.checked },
                      })
                    }
                    className="h-4 w-4 accent-[#E54826]"
                  />
                </div>

                <TemplatePickerGrid
                  compact
                  selectedTemplateId={manifest.captions.template_id || "hormozi_punch"}
                  onSelectTemplate={(tid) =>
                    setManifest({
                      ...manifest,
                      captions: {
                        ...manifest.captions,
                        template_id: tid,
                      },
                    })
                  }
                  selectedVariant={
                    manifest.captions.template_overrides?.variant === "kumar"
                      ? "kumar"
                      : "monument"
                  }
                  onSelectVariant={(v) =>
                    setManifest({
                      ...manifest,
                      captions: {
                        ...manifest.captions,
                        template_overrides: {
                          ...(manifest.captions.template_overrides || {}),
                          variant: v,
                        },
                      },
                    })
                  }
                />

                <div className="space-y-2 rounded-xl border border-[#181715]/10 bg-[#F5F2EB]/70 p-3">
                  <div className="flex items-center justify-between">
                    <label className="text-xs font-medium text-[#181715]">
                      3.5s On-Screen Hook Banner
                    </label>
                    <input
                      type="checkbox"
                      checked={manifest.show_hook_banner ?? true}
                      onChange={(e) =>
                        setManifest({ ...manifest, show_hook_banner: e.target.checked })
                      }
                      className="h-4 w-4 accent-[#E54826]"
                    />
                  </div>
                  <input
                    type="text"
                    maxLength={55}
                    placeholder="Scroll-stopping hook (<=55 chars)"
                    value={manifest.on_screen_hook ?? ""}
                    onChange={(e) => setManifest({ ...manifest, on_screen_hook: e.target.value })}
                    className="w-full rounded-lg border border-[#181715]/15 bg-[#FCFBF8] px-3 py-1.5 text-xs text-[#181715]"
                  />
                </div>

                <div className="space-y-2.5 rounded-xl border border-[#181715]/10 bg-[#F5F2EB]/70 p-3">
                  <div className="text-xs font-semibold text-[#181715]">
                    Platform Captions &amp; Hashtags
                  </div>
                  <label className="block space-y-1 text-[11px]">
                    <span className="text-[#5E5A53]">One-Line Caption (&le;110 chars)</span>
                    <input
                      type="text"
                      maxLength={110}
                      value={manifest.one_line_caption ?? ""}
                      onChange={(e) =>
                        setManifest({
                          ...manifest,
                          one_line_caption: e.target.value,
                          social_caption: e.target.value,
                        })
                      }
                      className="w-full rounded-lg border border-[#181715]/15 bg-[#FCFBF8] px-2.5 py-1.5 text-xs text-[#181715]"
                    />
                  </label>
                  <label className="block space-y-1 text-[11px]">
                    <span className="text-[#5E5A53]">YT Shorts Title (&le;85 chars)</span>
                    <input
                      type="text"
                      maxLength={100}
                      value={manifest.yt_shorts_title ?? ""}
                      onChange={(e) =>
                        setManifest({ ...manifest, yt_shorts_title: e.target.value })
                      }
                      className="w-full rounded-lg border border-[#181715]/15 bg-[#FCFBF8] px-2.5 py-1.5 text-xs text-[#181715]"
                    />
                  </label>

                  {/* Interactive IG Hashtags */}
                  <div className="space-y-1">
                    <span className="text-[11px] text-fuchsia-300">IG Hashtags (3–5)</span>
                    <div className="flex flex-wrap gap-1">
                      {(manifest.ig_hashtags || []).map((tag) => (
                        <span
                          key={`ed-ig-${tag}`}
                          className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] ${
                            (manifest.scraped_tags_used || []).includes(tag)
                              ? "border border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                              : "border border-[#181715]/15 bg-[#FCFBF8] text-[#181715]"
                          }`}
                        >
                          {tag}
                          <button
                            type="button"
                            onClick={() =>
                              setManifest({
                                ...manifest,
                                ig_hashtags: (manifest.ig_hashtags || []).filter((t) => t !== tag),
                              })
                            }
                            className="text-[#5E5A53] hover:text-rose-400"
                          >
                            <X className="h-2.5 w-2.5" />
                          </button>
                        </span>
                      ))}
                    </div>
                    <div className="flex gap-1">
                      <input
                        type="text"
                        placeholder="Add IG tag"
                        value={newIgTag}
                        onChange={(e) => setNewIgTag(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            addHashtag("ig", newIgTag);
                          }
                        }}
                        className="flex-1 rounded border border-[#181715]/15 bg-[#FCFBF8] px-2 py-1 text-[11px] text-[#181715]"
                      />
                      <button
                        type="button"
                        onClick={() => addHashtag("ig", newIgTag)}
                        className="rounded border border-[#181715]/15 bg-[#EAE5DC] px-2 py-1 text-[11px] text-[#181715] hover:bg-[#EAE5DC]"
                      >
                        <Plus className="h-3 w-3" />
                      </button>
                    </div>
                  </div>

                  {/* Interactive YT Hashtags */}
                  <div className="space-y-1">
                    <span className="text-[11px] text-rose-300">YT Hashtags (3–5)</span>
                    <div className="flex flex-wrap gap-1">
                      {(manifest.yt_hashtags || []).map((tag) => (
                        <span
                          key={`ed-yt-${tag}`}
                          className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] ${
                            (manifest.scraped_tags_used || []).includes(tag)
                              ? "border border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                              : "border border-[#181715]/15 bg-[#FCFBF8] text-[#181715]"
                          }`}
                        >
                          {tag}
                          <button
                            type="button"
                            onClick={() =>
                              setManifest({
                                ...manifest,
                                yt_hashtags: (manifest.yt_hashtags || []).filter((t) => t !== tag),
                              })
                            }
                            className="text-[#5E5A53] hover:text-rose-400"
                          >
                            <X className="h-2.5 w-2.5" />
                          </button>
                        </span>
                      ))}
                    </div>
                    <div className="flex gap-1">
                      <input
                        type="text"
                        placeholder="Add YT tag"
                        value={newYtTag}
                        onChange={(e) => setNewYtTag(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            addHashtag("yt", newYtTag);
                          }
                        }}
                        className="flex-1 rounded border border-[#181715]/15 bg-[#FCFBF8] px-2 py-1 text-[11px] text-[#181715]"
                      />
                      <button
                        type="button"
                        onClick={() => addHashtag("yt", newYtTag)}
                        className="rounded border border-[#181715]/15 bg-[#EAE5DC] px-2 py-1 text-[11px] text-[#181715] hover:bg-[#EAE5DC]"
                      >
                        <Plus className="h-3 w-3" />
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-1.5 pt-1">
                    <button
                      type="button"
                      onClick={() =>
                        copyPlatformText(
                          "ig",
                          formatCopyForInstagram({
                            one_line_caption: manifest.one_line_caption,
                            social_caption: manifest.social_caption,
                            credit_line: manifest.credit_line,
                            ig_hashtags: manifest.ig_hashtags,
                          })
                        )
                      }
                      className="clay-button clay-button-paper px-2 py-1.5 text-[11px] font-medium"
                    >
                      {copiedPlatform === "ig" ? (
                        <Check className="h-3 w-3 text-[#168457]" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                      Copy for Instagram
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        copyPlatformText(
                          "yt",
                          formatCopyForYouTube({
                            yt_shorts_title: manifest.yt_shorts_title,
                            hook_title: manifest.hook_title,
                            one_line_caption: manifest.one_line_caption,
                            social_caption: manifest.social_caption,
                            credit_line: manifest.credit_line,
                            yt_hashtags: manifest.yt_hashtags,
                          }).full
                        )
                      }
                      className="clay-button clay-button-paper px-2 py-1.5 text-[11px] font-medium"
                    >
                      {copiedPlatform === "yt" ? (
                        <Check className="h-3 w-3 text-[#168457]" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                      Copy for YouTube
                    </button>
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs font-medium text-[#181715]">
                    <span>
                      Transcript Document Editor ({manifest.captions.words.length} words)
                    </span>
                    {originalWords.length > manifest.captions.words.length && (
                      <button
                        type="button"
                        onClick={() =>
                          setManifest({
                            ...manifest,
                            captions: { ...manifest.captions, words: structuredClone(originalWords) },
                          })
                        }
                        className="text-[11px] text-[#E54826] hover:underline"
                      >
                        Restore All Words
                      </button>
                    )}
                  </div>
                  <div className="max-h-72 space-y-1.5 overflow-y-auto pr-1">
                    {manifest.captions.words.map((w, idx) => (
                      <div
                        key={w.id}
                        className="flex items-center gap-1.5 rounded-lg border border-[#181715]/10 bg-[#EAE5DC]/70 px-2 py-1.5 text-xs"
                      >
                        <input
                          type="text"
                          value={w.word}
                          onChange={(e) => {
                            const nextWords = [...manifest.captions.words];
                            nextWords[idx] = { ...w, word: e.target.value };
                            setManifest({
                              ...manifest,
                              captions: { ...manifest.captions, words: nextWords },
                            });
                          }}
                          className="w-24 rounded border border-[#181715]/10 bg-[#FCFBF8] px-2 py-1 text-[#181715]"
                        />
                        <span className="text-[10px] text-[#5E5A53]">
                          {w.start.toFixed(2)}s–{w.end.toFixed(2)}s
                        </span>
                        <label className="ml-auto flex items-center gap-1 text-[11px] text-[#5E5A53]">
                          <input
                            type="checkbox"
                            checked={w.emphasis}
                            onChange={(e) => {
                              const nextWords = [...manifest.captions.words];
                              nextWords[idx] = { ...w, emphasis: e.target.checked };
                              setManifest({
                                ...manifest,
                                captions: { ...manifest.captions, words: nextWords },
                              });
                            }}
                            className="accent-amber-400"
                          />
                          Pop
                        </label>
                        {idx === 0 && manifest.captions.words.length > 1 && (
                          <button
                            type="button"
                            onClick={() => {
                              const nextWords = manifest.captions.words.slice(1);
                              const nextStart = nextWords[0]?.start ?? 0;
                              const nextShots = manifest.shots.map((s, sIdx) =>
                                sIdx === 0 && nextStart < s.end - 0.5
                                  ? { ...s, start: Number(nextStart.toFixed(2)) }
                                  : s
                              );
                              setManifest({
                                ...manifest,
                                shots: nextShots,
                                captions: { ...manifest.captions, words: nextWords },
                              });
                            }}
                            className="rounded border border-[#181715]/15 px-1.5 py-0.5 text-[10px] text-[#5E5A53] hover:border-rose-500 hover:text-rose-300"
                            title="Trim start word"
                          >
                            Trim Start
                          </button>
                        )}
                        {idx === manifest.captions.words.length - 1 &&
                          manifest.captions.words.length > 1 && (
                            <button
                              type="button"
                              onClick={() => {
                                const nextWords = manifest.captions.words.slice(0, -1);
                                const nextEnd = nextWords[nextWords.length - 1]?.end;
                                const nextShots =
                                  nextEnd !== undefined
                                    ? manifest.shots.map((s, sIdx) =>
                                        sIdx === manifest.shots.length - 1 && nextEnd > s.start + 0.5
                                          ? { ...s, end: Number(nextEnd.toFixed(2)) }
                                          : s
                                      )
                                    : manifest.shots;
                                setManifest({
                                  ...manifest,
                                  shots: nextShots,
                                  captions: { ...manifest.captions, words: nextWords },
                                });
                              }}
                              className="rounded border border-[#181715]/15 px-1.5 py-0.5 text-[10px] text-[#5E5A53] hover:border-rose-500 hover:text-rose-300"
                              title="Trim end word"
                            >
                              Trim End
                            </button>
                          )}
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}

            {activeTab === "thumbnail" && (
              <div className="space-y-4">
                <div className="space-y-2">
                  <div className="text-xs font-medium text-[#181715]">
                    Auto-Picked Candidate Frames (1-Click Swap)
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    {(manifest.thumbnail?.candidates || []).map((cand) => {
                      const isActive =
                        (manifest.thumbnail?.active_candidate_index ?? 1) === cand.index;
                      const candUrl = `/api/jobs/${jobId}/clips/${clipId}/thumbnail?kind=candidate_${cand.index}&v=${clip.render_version ?? 1}`;
                      return (
                        <button
                          key={cand.index}
                          type="button"
                          onClick={() =>
                            handleThumbnailUpdate({ active_candidate_index: cand.index })
                          }
                          disabled={savingThumb}
                          className={`group relative aspect-[9/16] overflow-hidden rounded-xl border-2 transition ${
                            isActive
                              ? "border-[#E54826] ring-2 ring-[#E54826]/30"
                              : "border-[#181715]/15 hover:border-[#181715]/40"
                          }`}
                        >
                          <AuthProtectedImage
                            src={candUrl}
                            alt={`Candidate ${cand.index}`}
                            className="h-full w-full object-cover"
                          />
                          <div className="absolute inset-x-0 bottom-0 bg-black/75 px-1.5 py-0.5 text-[10px] text-[#181715]">
                            #{cand.index} • {cand.timestamp_sec.toFixed(1)}s
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="space-y-2 rounded-xl border border-[#181715]/10 bg-[#F5F2EB]/70 p-3">
                  <div className="flex items-center justify-between">
                    <label className="text-xs font-medium text-[#181715]">Show Text Overlay</label>
                    <input
                      type="checkbox"
                      checked={manifest.thumbnail?.show_text_overlay ?? true}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        setManifest({
                          ...manifest,
                          thumbnail: {
                            ...(manifest.thumbnail || {
                              active_candidate_index: 1,
                              show_text_overlay: true,
                              thumbnail_text: "",
                              clean_path: "",
                              rendered_path: "",
                              candidates: [],
                            }),
                            show_text_overlay: checked,
                          },
                        });
                      }}
                      className="h-4 w-4 accent-[#E54826]"
                    />
                  </div>
                  <label className="block space-y-1 text-[11px]">
                    <span className="text-[#5E5A53]">Cover Text (2–4 words, &le;24 chars)</span>
                    <input
                      type="text"
                      maxLength={32}
                      value={manifest.thumbnail?.thumbnail_text ?? ""}
                      onChange={(e) =>
                        setManifest({
                          ...manifest,
                          thumbnail: {
                            ...(manifest.thumbnail || {
                              active_candidate_index: 1,
                              show_text_overlay: true,
                              thumbnail_text: "",
                              clean_path: "",
                              rendered_path: "",
                              candidates: [],
                            }),
                            thumbnail_text: e.target.value,
                          },
                        })
                      }
                      className="w-full rounded-lg border border-[#181715]/15 bg-[#FCFBF8] px-3 py-1.5 text-xs text-[#181715]"
                    />
                  </label>
                  <button
                    type="button"
                    onClick={() => handleThumbnailUpdate()}
                    disabled={savingThumb}
                    className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-[#E54826] px-3 py-2 text-xs font-semibold text-white hover:bg-[#D23E1D] disabled:opacity-50"
                  >
                    {savingThumb ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <RefreshCw className="h-3.5 w-3.5" />
                    )}
                    Update Thumbnail (&lt;300ms)
                  </button>
                </div>

                {(clip.preview_thumb_text_url || clip.thumb_text_url || clip.thumbnail_url) && (
                  <button
                    type="button"
                    onClick={() =>
                      void downloadSignedAsset(
                        jobId,
                        clipId,
                        "thumb_text",
                        `${jobId}_${clipId}_thumb_text.jpg`
                      )
                    }
                    className="clay-button clay-button-paper w-full px-3 py-2 text-xs"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download Thumbnail (.jpg)
                  </button>
                )}
              </div>
            )}

            {activeTab === "audio" && (
              <>
                <div className="space-y-1.5">
                  <label className="flex items-center justify-between text-xs font-medium text-[#181715]">
                    <span className="flex items-center gap-1.5">
                      <Volume2 className="h-3.5 w-3.5" /> Two-Pass Loudnorm Target
                    </span>
                    <span>{manifest.audio.target_lufs.toFixed(1)} LUFS</span>
                  </label>
                  <input
                    type="range"
                    min={-20}
                    max={-8}
                    step={0.5}
                    value={manifest.audio.target_lufs}
                    onChange={(e) =>
                      setManifest({
                        ...manifest,
                        audio: { ...manifest.audio, target_lufs: Number(e.target.value) },
                      })
                    }
                    className="w-full accent-[#E54826]"
                  />
                </div>

                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-[#181715]">
                    Silence Trimming (Pause Threshold)
                  </label>
                  <select
                    value={manifest.audio.silence_trim_ms}
                    onChange={(e) =>
                      setManifest({
                        ...manifest,
                        audio: { ...manifest.audio, silence_trim_ms: Number(e.target.value) },
                      })
                    }
                    className="w-full rounded-lg border border-[#181715]/15 bg-[#EAE5DC]/70 px-3 py-2 text-xs text-[#181715]"
                  >
                    <option value={0}>Off (0 ms)</option>
                    <option value={400}>Tighten pauses &gt; 400 ms</option>
                    <option value={700}>Moderate pauses &gt; 700 ms</option>
                  </select>
                </div>

                {manifest.metadata && (
                  <div className="rounded-xl border border-[#181715]/10 bg-[#EAE5DC]/70 p-3 text-[11px] text-[#5E5A53]">
                    <div className="mb-1 font-semibold text-[#181715]">Pipeline Engines Used</div>
                    <div>Shot Detector: {manifest.metadata.shot_detector}</div>
                    <div>Layout Router: {manifest.metadata.layout_router}</div>
                    <div>Face Detector: {manifest.metadata.face_detector}</div>
                    <div>Active Speaker: {manifest.metadata.active_speaker_detector}</div>
                    <div>Aligner: {manifest.metadata.aligner}</div>
                    <div>Encoder: {manifest.metadata.encoder}</div>
                  </div>
                )}

                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-[#181715]">manifest.json Preview</div>
                  <pre className="max-h-60 overflow-auto rounded-lg border border-[#181715]/10 bg-[#EAE5DC]/70 p-3 text-[10px] text-[#5E5A53]">
                    {JSON.stringify(manifest, null, 2)}
                  </pre>
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
