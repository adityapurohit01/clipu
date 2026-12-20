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
  FileText,
  Film,
  Image as ImageIcon,
  Loader2,
  Package,
  RefreshCw,
  RotateCcw,
  Sliders,
  Layers,
  Trash2,
} from "lucide-react";
import {
  bakeClip,
  createBrandKit,
  deleteBrandKit,
  deleteCustomFont,
  downloadExportKitZip,
  downloadSignedAsset,
  emojiPngUrl,
  fetchProtectedAssetUrl,
  formatCopyForInstagram,
  formatCopyForYouTube,
  generateAiClipThumbnail,
  getJob,
  getTemplates,
  listBrandKits,
  listCustomFonts,
  listNotoEmojis,
  mediaUrl,
  patchClipTextLayout,
  rerenderClipWithTemplate,
  updateClipManifestAndRerender,
  upgradeClipNleKit,
  uploadCustomFont,
} from "@/lib/api";
import { DepthPreviewPlayer } from "@/components/DepthPreviewPlayer";
import { DepthStyleDrawer } from "@/components/DepthStyleDrawer";
import { InteractiveItemKind } from "@/components/InteractiveStageOverlay";
import { TemplatePickerGrid } from "@/components/TemplatePickerGrid";
import { TranscriptConfidenceEditor } from "@/components/TranscriptConfidenceEditor";
import { useAuth } from "@/lib/supabase";
import {
  BrandKit,
  CaptionTemplateSpec,
  ClipManifest,
  ClipSummary,
  CustomFontItem,
  DepthHeroBeat,
  DepthRenderMode,
  EmojiOverlaySpec,
  HookBarLayout,
  HookBarStyle,
  JobRecord,
  MusicBedType,
  PolishFxConfig,
  TemplateMode,
  TextLayoutConfig,
  WordItem,
} from "@/types/manifest";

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
  const { loading: authLoading, authenticated, billing, refreshBilling } = useAuth();
  const planTier = billing?.user?.plan_tier || "free";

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
  const [templateMode, setTemplateMode] = useState<TemplateMode>("single");
  const [preferredTemplateIds, setPreferredTemplateIds] = useState<string[]>([
    "desi_podcast_pill",
    "shamani_serif",
  ]);
  const [selectedTemplateId, setSelectedTemplateId] = useState("hormozi_punch");
  const [selectedVariant, setSelectedVariant] = useState<"monument" | "kumar">("monument");
  const [rerenderingTemplate, setRerenderingTemplate] = useState(false);
  const [downloadingKey, setDownloadingKey] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  // Sprint 3: Depth Preview & 5-Slider Drawer + Brand Kits + Pro NLE
  const [templates, setTemplates] = useState<CaptionTemplateSpec[]>([]);
  const [brandKits, setBrandKits] = useState<BrandKit[]>([]);
  const [customFonts, setCustomFonts] = useState<CustomFontItem[]>([]);
  const [notoEmojis, setNotoEmojis] = useState<{ shortcode: string; url: string }[]>([]);
  const [episodePackOpen, setEpisodePackOpen] = useState(true);
  const [depthRenderMode, setDepthRenderMode] = useState<DepthRenderMode>("hero_only");
  const [heroYOffset, setHeroYOffset] = useState(0);
  const [heroScale, setHeroScale] = useState(1.0);
  const [feather, setFeather] = useState(1.5);
  const [choke, setChoke] = useState(0);
  const [showSafeZones, setShowSafeZones] = useState(false);
  const [brandOverrides, setBrandOverrides] = useState<{
    font_name: string;
    primary_hex: string;
    active_hex: string;
    outline: number;
    custom_font_id?: string;
    custom_font_object_key?: string;
  }>({
    font_name: "Anton",
    primary_hex: "#FFFFFF",
    active_hex: "#FEF08A",
    outline: 4,
  });
  const [heroBeatsDraft, setHeroBeatsDraft] = useState<DepthHeroBeat[]>([]);
  const [rerenderingDepth, setRerenderingDepth] = useState(false);
  const [unlockingNle, setUnlockingNle] = useState(false);
  const [generatingAiThumb, setGeneratingAiThumb] = useState(false);
  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [manifestDraft, setManifestDraft] = useState<ClipManifest | null>(null);
  const [savingTranscript, setSavingTranscript] = useState(false);

  // Decoupled Live Interactive Drag-and-Slide Text Canvas & Deferred HD Bake
  const [interactiveEditMode, setInteractiveEditMode] = useState(false);
  const [textLayoutDraft, setTextLayoutDraft] = useState<TextLayoutConfig | null>(null);
  const [selectedCue, setSelectedCue] = useState<{ id: string; kind: InteractiveItemKind } | null>(null);
  const [savingTextLayout, setSavingTextLayout] = useState(false);
  const [textLayoutDirty, setTextLayoutDirty] = useState(false);
  const [bakingHd, setBakingHd] = useState(false);
  const layoutSaveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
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
    if (!authenticated) return;
    getTemplates().then(setTemplates).catch(() => {});
    listBrandKits().then(setBrandKits).catch(() => {});
    listCustomFonts().then(setCustomFonts).catch(() => {});
    listNotoEmojis().then(setNotoEmojis).catch(() => {});
  }, [authenticated]);

  // Dynamically register uploaded Pro custom fonts in browser document.fonts for live preview
  useEffect(() => {
    if (customFonts.length === 0 || typeof window === "undefined") return;
    let cancelled = false;
    (async () => {
      for (const cf of customFonts) {
        try {
          const already = Array.from(document.fonts).some(
            (f) => f.family === cf.font_name && f.status === "loaded"
          );
          if (already) continue;
          const blobUrl = await fetchProtectedAssetUrl(cf.file_url);
          if (cancelled) return;
          const face = new FontFace(cf.font_name, `url(${blobUrl})`);
          const loaded = await face.load();
          document.fonts.add(loaded);
        } catch {
          // Best-effort browser font preview; FFmpeg bake resolves server-side
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [customFonts]);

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
      const tpl =
        selectedClip.manifest?.captions?.template_id ||
        selectedClip.template_id ||
        "hormozi_punch";
      setSelectedTemplateId(tpl);
      const tMode =
        selectedClip.template_mode ||
        selectedClip.manifest?.captions?.template_mode ||
        job?.template_mode ||
        "single";
      setTemplateMode(tMode);
      const prefIds =
        selectedClip.preferred_template_ids ||
        selectedClip.manifest?.captions?.preferred_template_ids ||
        job?.preferred_template_ids ||
        [];
      if (prefIds.length > 0) {
        setPreferredTemplateIds(prefIds);
      }
      const v = selectedClip.manifest?.captions?.template_overrides?.variant;
      if (v === "kumar" || v === "monument") {
        setSelectedVariant(v);
      }
      setDepthRenderMode(selectedClip.manifest?.depth_render_mode || "hero_only");
      setHeroYOffset(selectedClip.manifest?.hero_y_offset ?? 0);
      setHeroScale(selectedClip.manifest?.hero_scale ?? 1.0);
      setFeather(selectedClip.manifest?.matte_feather_px ?? 1.5);
      setChoke(selectedClip.manifest?.matte_choke_px ?? 0);
      setHeroBeatsDraft(selectedClip.manifest?.depth_hero_beats || []);
      const tl = selectedClip.text_layout || selectedClip.manifest?.text_layout || null;
      setTextLayoutDraft(tl);
      setTextLayoutDirty(false);
      setManifestDraft(
        selectedClip.manifest ? structuredClone(selectedClip.manifest) : null
      );
      if (tl?.foreground_cues?.length) {
        setSelectedCue({ id: tl.foreground_cues[0].id, kind: "fg" });
      } else if (tl?.depth_beats?.length) {
        setSelectedCue({ id: tl.depth_beats[0].id, kind: "depth" });
      } else {
        setSelectedCue(null);
      }
      const ov = (selectedClip.manifest?.captions?.template_overrides || {}) as Record<string, unknown>;
      setBrandOverrides({
        font_name: typeof ov.font_name === "string" ? ov.font_name : "Anton",
        primary_hex: typeof ov.primary_hex === "string" ? ov.primary_hex : "#FFFFFF",
        active_hex: typeof ov.active_hex === "string" ? ov.active_hex : "#FEF08A",
        outline: typeof ov.outline === "number" ? ov.outline : 4,
        custom_font_id:
          typeof ov.custom_font_id === "string" ? ov.custom_font_id : undefined,
        custom_font_object_key:
          typeof ov.custom_font_object_key === "string"
            ? ov.custom_font_object_key
            : undefined,
      });
    }
  }, [selectedClip?.clip_id, selectedClip?.render_version]);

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

  function scheduleTextLayoutSave(nextLayout: TextLayoutConfig) {
    setTextLayoutDraft(nextLayout);
    setTextLayoutDirty(true);
    if (layoutSaveTimerRef.current) clearTimeout(layoutSaveTimerRef.current);
    if (!job || !selectedClip) return;
    const jidLocal = job.id || job.job_id || jobId;
    const cidLocal = selectedClip.clip_id;
    layoutSaveTimerRef.current = setTimeout(async () => {
      setSavingTextLayout(true);
      try {
        await patchClipTextLayout(jidLocal, cidLocal, nextLayout);
      } catch {
        // Non-blocking save; Bake HD sends full draft anyway
      } finally {
        setSavingTextLayout(false);
      }
    }, 350);
  }

  function handleUpdateCuePosition(
    id: string,
    kind: InteractiveItemKind,
    xPx: number,
    yPx: number
  ) {
    if (!textLayoutDraft) return;
    if (kind === "fg") {
      scheduleTextLayoutSave({
        ...textLayoutDraft,
        foreground_cues: textLayoutDraft.foreground_cues.map((c) =>
          c.id === id ? { ...c, x_px: xPx, y_px: yPx, is_user_overridden: true } : c
        ),
      });
    } else if (kind === "depth") {
      scheduleTextLayoutSave({
        ...textLayoutDraft,
        depth_beats: textLayoutDraft.depth_beats.map((b) =>
          b.id === id ? { ...b, x_px: xPx, y_px: yPx, is_user_overridden: true } : b
        ),
      });
    } else if (kind === "hook" && textLayoutDraft.hook_bar) {
      scheduleTextLayoutSave({
        ...textLayoutDraft,
        hook_bar: {
          ...textLayoutDraft.hook_bar,
          x_px: xPx,
          y_px: yPx,
          is_user_overridden: true,
        },
      });
    } else if (kind === "emoji") {
      scheduleTextLayoutSave({
        ...textLayoutDraft,
        emoji_overlays: (textLayoutDraft.emoji_overlays || []).map((em) =>
          em.id === id ? { ...em, x_px: xPx, y_px: yPx, is_user_overridden: true } : em
        ),
      });
    }
  }

  function handleUpdateSelectedCueProps(patch: {
    scale?: number;
    rotation_deg?: number;
    x_px?: number;
    y_px?: number;
    lines?: string[];
    resetToAi?: boolean;
    kicker?: string;
    title?: string;
    hookStyle?: HookBarStyle;
    hookEnabled?: boolean;
    size_px?: number;
    start_sec?: number;
    end_sec?: number;
  }) {
    if (!textLayoutDraft || !selectedCue) return;
    if (selectedCue.kind === "fg") {
      scheduleTextLayoutSave({
        ...textLayoutDraft,
        foreground_cues: textLayoutDraft.foreground_cues.map((c) => {
          if (c.id !== selectedCue.id) return c;
          if (patch.resetToAi) {
            return {
              ...c,
              x_px: c.ai_x_px,
              y_px: c.ai_y_px,
              scale: 1.0,
              rotation_deg: 0.0,
              is_user_overridden: false,
            };
          }
          return {
            ...c,
            ...(patch.scale !== undefined ? { scale: patch.scale } : {}),
            ...(patch.rotation_deg !== undefined ? { rotation_deg: patch.rotation_deg } : {}),
            ...(patch.x_px !== undefined ? { x_px: patch.x_px } : {}),
            ...(patch.y_px !== undefined ? { y_px: patch.y_px } : {}),
            ...(patch.lines !== undefined ? { lines: patch.lines } : {}),
            is_user_overridden: true,
          };
        }),
      });
    } else if (selectedCue.kind === "depth") {
      scheduleTextLayoutSave({
        ...textLayoutDraft,
        depth_beats: textLayoutDraft.depth_beats.map((b) => {
          if (b.id !== selectedCue.id) return b;
          if (patch.resetToAi) {
            return {
              ...b,
              x_px: b.ai_x_px,
              y_px: b.ai_y_px,
              scale: 1.0,
              rotation_deg: 0.0,
              is_user_overridden: false,
            };
          }
          return {
            ...b,
            ...(patch.scale !== undefined ? { scale: patch.scale } : {}),
            ...(patch.rotation_deg !== undefined ? { rotation_deg: patch.rotation_deg } : {}),
            ...(patch.x_px !== undefined ? { x_px: patch.x_px } : {}),
            ...(patch.y_px !== undefined ? { y_px: patch.y_px } : {}),
            ...(patch.lines !== undefined ? { lines: patch.lines } : {}),
            is_user_overridden: true,
          };
        }),
      });
    } else if (selectedCue.kind === "hook" && textLayoutDraft.hook_bar) {
      const hb = textLayoutDraft.hook_bar;
      scheduleTextLayoutSave({
        ...textLayoutDraft,
        hook_bar: patch.resetToAi
          ? {
              ...hb,
              x_px: 540,
              y_px: 330,
              scale: 1.0,
              rotation_deg: 0.0,
              is_user_overridden: false,
            }
          : {
              ...hb,
              ...(patch.kicker !== undefined ? { kicker: patch.kicker } : {}),
              ...(patch.title !== undefined ? { title: patch.title } : {}),
              ...(patch.hookStyle !== undefined ? { style: patch.hookStyle } : {}),
              ...(patch.hookEnabled !== undefined ? { enabled: patch.hookEnabled } : {}),
              ...(patch.scale !== undefined ? { scale: patch.scale } : {}),
              ...(patch.rotation_deg !== undefined ? { rotation_deg: patch.rotation_deg } : {}),
              ...(patch.x_px !== undefined ? { x_px: patch.x_px } : {}),
              ...(patch.y_px !== undefined ? { y_px: patch.y_px } : {}),
              is_user_overridden: true,
            },
      });
    } else if (selectedCue.kind === "emoji") {
      scheduleTextLayoutSave({
        ...textLayoutDraft,
        emoji_overlays: (textLayoutDraft.emoji_overlays || []).map((em) =>
          em.id === selectedCue.id
            ? {
                ...em,
                ...(patch.x_px !== undefined ? { x_px: patch.x_px } : {}),
                ...(patch.y_px !== undefined ? { y_px: patch.y_px } : {}),
                ...(patch.size_px !== undefined ? { size_px: patch.size_px } : {}),
                ...(patch.start_sec !== undefined ? { start_sec: patch.start_sec } : {}),
                ...(patch.end_sec !== undefined ? { end_sec: patch.end_sec } : {}),
                is_user_overridden: true,
              }
            : em
        ),
      });
    }
  }

  function handleSelectOrEnableHookBar() {
    if (!textLayoutDraft || !selectedClip) return;
    if (!textLayoutDraft.hook_bar) {
      const nextHb: HookBarLayout = {
        enabled: true,
        kicker: (job?.source_channel_name || "HIGHLIGHT").slice(0, 24).toUpperCase(),
        title: (selectedClip.on_screen_hook || selectedClip.hook_title || "Watch this").slice(0, 65),
        x_px: 540,
        y_px: 330,
        scale: 1.0,
        rotation_deg: 0.0,
        style: "shamani_dark",
        is_user_overridden: true,
      };
      scheduleTextLayoutSave({ ...textLayoutDraft, hook_bar: nextHb });
    }
    setSelectedCue({ id: "hook_bar", kind: "hook" });
  }

  function handleToggleProgressBar() {
    if (!textLayoutDraft) return;
    scheduleTextLayoutSave({
      ...textLayoutDraft,
      progress_bar_enabled: !(textLayoutDraft.progress_bar_enabled ?? true),
    });
  }

  function handleAddEmojiOverlay(shortcode: string) {
    if (!textLayoutDraft || !selectedClip) return;
    const tNow = videoRef.current?.currentTime ?? 0.5;
    const maxDur = Math.max(2.0, selectedClip.duration_sec || 10);
    const startSec = Math.max(0.2, Math.min(maxDur - 1.5, Number(tNow.toFixed(2))));
    const endSec = Math.min(maxDur - 0.1, Number((startSec + 1.8).toFixed(2)));
    const newEmoji: EmojiOverlaySpec = {
      id: `em_${Date.now().toString(36)}`,
      shortcode,
      start_sec: startSec,
      end_sec: endSec,
      x_px: 800,
      y_px: 520,
      size_px: 96,
      is_user_overridden: true,
    };
    scheduleTextLayoutSave({
      ...textLayoutDraft,
      emoji_overlays: [...(textLayoutDraft.emoji_overlays || []), newEmoji],
    });
    setSelectedCue({ id: newEmoji.id, kind: "emoji" });
  }

  function handleRemoveEmojiOverlay(id: string) {
    if (!textLayoutDraft) return;
    const remaining = (textLayoutDraft.emoji_overlays || []).filter((e) => e.id !== id);
    scheduleTextLayoutSave({ ...textLayoutDraft, emoji_overlays: remaining });
    setSelectedCue(null);
  }

  async function handleUploadCustomFont(file: File) {
    const uploaded = await uploadCustomFont(file);
    setCustomFonts((prev) => [uploaded, ...prev]);
    setBrandOverrides((prev) => ({
      ...prev,
      font_name: uploaded.font_name,
      custom_font_id: uploaded.id,
      custom_font_object_key: undefined,
    }));
    setToast(`Uploaded Pro font "${uploaded.font_name}". Click Re-Render HD to bake it.`);
  }

  async function handleDeleteCustomFont(fontId: string) {
    await deleteCustomFont(fontId);
    setCustomFonts((prev) => prev.filter((f) => f.id !== fontId));
    setBrandOverrides((prev) =>
      prev.custom_font_id === fontId
        ? { ...prev, custom_font_id: undefined, custom_font_object_key: undefined, font_name: "Anton" }
        : prev
    );
    setToast("Custom font deleted.");
  }

  function handleUpdatePolishFx(patch: Partial<PolishFxConfig>) {
    if (!textLayoutDraft) return;
    const prevFx: PolishFxConfig = textLayoutDraft.fx || {
      enable_dynamic_zooms: true,
      enable_sfx: true,
      music_bed: "none",
      enable_broll: false,
    };
    scheduleTextLayoutSave({
      ...textLayoutDraft,
      fx: { ...prevFx, ...patch },
    });
  }

  function handleRemoveBrollBeat(beatId: string) {
    if (!textLayoutDraft) return;
    scheduleTextLayoutSave({
      ...textLayoutDraft,
      broll_beats: (textLayoutDraft.broll_beats || []).filter((b) => b.id !== beatId),
    });
  }

  async function handleBakeHd() {
    if (!job || !selectedClip) return;
    setBakingHd(true);
    setToast(null);
    try {
      const jidLocal = job.id || job.job_id || jobId;
      const res = await bakeClip(jidLocal, selectedClip.clip_id, textLayoutDraft);
      setTextLayoutDirty(false);
      await loadJob();
      setInteractiveEditMode(false);
      const modeLabel = res.used_fast_bake
        ? res.rematted_intervals.length > 0
          ? "Fast HD Bake (with incremental matting)"
          : "Instant Fast HD Bake (0s re-matting)"
        : "Full HD Render";
      setToast(`${modeLabel} complete (v${res.render_version}).`);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "Failed to bake HD clip");
    } finally {
      setBakingHd(false);
    }
  }

  async function handleGenerateAiThumbnail() {
    if (!job || !selectedClip) return;
    setGeneratingAiThumb(true);
    setToast(null);
    try {
      const jidLocal = job.id || job.job_id || jobId;
      const res = await generateAiClipThumbnail(jidLocal, selectedClip.clip_id, {
        headline_override: hookDraft.trim() || undefined,
      });
      setStageView("thumb_text");
      await loadJob();
      setToast(
        `AI Thumbnail #${res.ai_generation_count} ready (${res.model_used} · ${res.remaining_for_clip} left for this clip).`
      );
    } catch (err) {
      setToast(err instanceof Error ? err.message : "AI thumbnail generation failed");
    } finally {
      setGeneratingAiThumb(false);
    }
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

  async function handleApplyTemplateAndRerender() {
    if (!job || !selectedClip) return;
    if (
      templateMode === "auto_preferred" &&
      (preferredTemplateIds.length < 2 || preferredTemplateIds.length > 4)
    ) {
      setToast("Select 2–4 styles for Multi-Pick Auto mode.");
      return;
    }
    setRerenderingTemplate(true);
    setToast(null);
    try {
      const jid = job.id || job.job_id || jobId;
      const usesMonument =
        selectedTemplateId === "monument_kumar_depth" ||
        (templateMode === "auto_preferred" &&
          preferredTemplateIds.includes("monument_kumar_depth"));
      const overrides = usesMonument ? { variant: selectedVariant } : undefined;
      await rerenderClipWithTemplate(
        jid,
        selectedClip.clip_id,
        templateMode === "auto" ? "auto" : selectedTemplateId,
        overrides,
        {
          template_mode: templateMode,
          preferred_template_ids:
            templateMode === "auto_preferred" ? preferredTemplateIds : undefined,
        }
      );
      await loadJob();
      setToast(
        templateMode === "single"
          ? `Re-rendered with "${selectedTemplateId}" template.`
          : `Auto Director planned and re-rendered "${selectedClip.clip_id}".`
      );
    } catch (err) {
      setToast(err instanceof Error ? err.message : "Failed to apply template");
    } finally {
      setRerenderingTemplate(false);
    }
  }

  async function handleDownloadZip(includeNle = false) {
    if (!job || !selectedClip) return;
    setDownloadingKey(includeNle ? "nle_zip" : "zip");
    try {
      await downloadExportKitZip(
        job.id || job.job_id || jobId,
        selectedClip.clip_id,
        undefined,
        includeNle
      );
    } catch (err) {
      setToast(err instanceof Error ? err.message : "ZIP export failed");
    } finally {
      setDownloadingKey(null);
    }
  }

  async function handleUnlockAndDownloadNle() {
    if (!job || !selectedClip) return;
    const jidLocal = job.id || job.job_id || jobId;
    if (selectedClip.nle_unlocked) {
      await handleDownloadZip(true);
      return;
    }
    setUnlockingNle(true);
    setToast(null);
    try {
      const res = await upgradeClipNleKit(jidLocal, selectedClip.clip_id);
      await loadJob();
      await refreshBilling();
      setToast(
        res.credits_charged > 0
          ? `Pro NLE Kit unlocked (-${res.credits_charged} credits). Downloading ZIP…`
          : "Pro NLE Kit ready. Downloading ZIP…"
      );
      await downloadExportKitZip(jidLocal, selectedClip.clip_id, undefined, true);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "Failed to unlock Pro NLE Kit");
    } finally {
      setUnlockingNle(false);
    }
  }

  function handleToggleBeatWord(w: WordItem) {
    const startKey = Math.round(w.start * 10);
    setHeroBeatsDraft((prev) => {
      const idx = prev.findIndex((b) => Math.round(b.start_sec * 10) === startKey);
      if (idx >= 0) {
        return prev.filter((_, i) => i !== idx);
      }
      if (prev.length >= 6) {
        return prev;
      }
      return [
        ...prev,
        {
          text: w.word.replace(/[^a-zA-Z0-9\u0900-\u097F]+/g, "").toUpperCase() || w.word,
          start_sec: w.start,
          end_sec: Math.max(w.start + 1.2, w.end + 0.6),
          emphasis: "punchline",
          promote_to_front: false,
        },
      ];
    });
  }

  function handleToggleExistingBeat(idx: number) {
    setHeroBeatsDraft((prev) =>
      prev.map((b, i) => (i === idx ? { ...b, promote_to_front: !b.promote_to_front } : b))
    );
  }

  async function handleSaveBrandKit(name: string) {
    try {
      const created = await createBrandKit(name, brandOverrides);
      setBrandKits((prev) => [created, ...prev]);
      setToast(`Saved Brand Kit "${created.name}".`);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "Could not save Brand Kit");
    }
  }

  async function handleDeleteBrandKit(kitId: string) {
    try {
      await deleteBrandKit(kitId);
      setBrandKits((prev) => prev.filter((k) => k.id !== kitId));
    } catch (err) {
      setToast(err instanceof Error ? err.message : "Could not delete Brand Kit");
    }
  }

  async function handleRerenderDepthAndStyle() {
    if (!job || !selectedClip) return;
    setRerenderingDepth(true);
    setToast(null);
    try {
      const jidLocal = job.id || job.job_id || jobId;
      const mergedOverrides: Record<string, unknown> = {
        ...(selectedClip.manifest?.captions?.template_overrides || {}),
        ...brandOverrides,
      };
      if (selectedTemplateId === "monument_kumar_depth") {
        mergedOverrides.variant = selectedVariant;
      }
      const updatedManifest = {
        ...selectedClip.manifest,
        depth_render_mode: depthRenderMode,
        hero_y_offset: heroYOffset,
        hero_scale: heroScale,
        matte_choke_px: choke,
        matte_feather_px: feather,
        depth_hero_beats: heroBeatsDraft,
        captions: {
          ...selectedClip.manifest.captions,
          template_id: selectedTemplateId,
          template_overrides: mergedOverrides,
        },
      };
      await updateClipManifestAndRerender(jidLocal, selectedClip.clip_id, updatedManifest, true);
      await loadJob();
      setToast("Depth & Brand Kit overrides burned into HD MP4.");
    } catch (err) {
      setToast(err instanceof Error ? err.message : "HD depth re-render failed");
    } finally {
      setRerenderingDepth(false);
    }
  }

  async function handleSaveTranscriptAndRerender() {
    if (!job || !selectedClip || !manifestDraft) return;
    setSavingTranscript(true);
    setToast(null);
    try {
      const jidLocal = job.id || job.job_id || jobId;
      await updateClipManifestAndRerender(
        jidLocal,
        selectedClip.clip_id,
        manifestDraft,
        true
      );
      await loadJob();
      setToast("Transcript edits & Trim-by-Text applied to HD video.");
    } catch (err) {
      setToast(
        err instanceof Error ? err.message : "Failed to re-render transcript edits"
      );
    } finally {
      setSavingTranscript(false);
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
  const activeCleanVideoUrl = mediaUrl(selectedClip?.preview_clean_video_url);
  const activeDepthProxyUrl = mediaUrl(
    selectedClip?.preview_depth_proxy_url || selectedClip?.depth_proxy_url
  );
  const activeSceneLayoutMap =
    selectedClip?.scene_layout_map ||
    selectedClip?.manifest?.scene_layout_map ||
    null;
  const activeSelectedCueObj =
    selectedCue && (selectedCue.kind === "fg" || selectedCue.kind === "depth")
      ? selectedCue.kind === "fg"
        ? textLayoutDraft?.foreground_cues.find((c) => c.id === selectedCue.id) || null
        : textLayoutDraft?.depth_beats.find((b) => b.id === selectedCue.id) || null
      : null;
  const activeSelectedHookBar =
    selectedCue?.kind === "hook" ? textLayoutDraft?.hook_bar || null : null;
  const activeSelectedEmoji =
    selectedCue?.kind === "emoji"
      ? (textLayoutDraft?.emoji_overlays || []).find((e) => e.id === selectedCue.id) || null
      : null;
  const activePlan =
    selectedClip?.template_plan ||
    selectedClip?.manifest?.captions?.template_plan ||
    null;
  const activeDepthTplId =
    activePlan?.depth_beats?.[0]?.template_id || selectedTemplateId;
  const activeTemplateSpec =
    templates.find((t) => t.template_id === activeDepthTplId) ||
    templates.find((t) => t.template_id === selectedTemplateId) ||
    null;
  const isDepthTemplate = Boolean(
    selectedClip?.depth_applied ||
      (activePlan?.depth_beats && activePlan.depth_beats.length > 0) ||
      activeTemplateSpec?.style?.has_depth_hero ||
      selectedTemplateId === "eclipse_depth" ||
      selectedTemplateId === "monument_kumar_depth"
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
    <div className="mx-auto max-w-7xl space-y-5 sm:space-y-6 px-3 sm:px-6 pt-5 sm:pt-6 pb-24 md:pb-16">
      {/* Top Breadcrumb & Job Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 sm:gap-3 min-w-0 w-full sm:w-auto">
          <Link
            href="/dashboard"
            className="clay-pill shrink-0 min-h-[36px] px-3 sm:px-3.5 py-1.5 text-xs font-semibold text-[#181715]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Studio
          </Link>
          <div className="min-w-0 flex-1">
            <h1 className="font-display text-base sm:text-lg font-bold text-[#181715] truncate max-w-full sm:max-w-xl">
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
            <div className="lg:col-span-5 rounded-[22px] sm:rounded-[26px] bg-[#171614] p-3.5 sm:p-6 shadow-clay border border-[#181715]/20 flex flex-col items-center space-y-3.5 sm:space-y-4">
              {/* Top Stage Bar: Media Switcher */}
              <div className="w-full flex flex-wrap items-center justify-between gap-2">
                <div className="glass-stage-hud inline-flex flex-wrap rounded-full p-1 text-[11px] font-medium">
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

                <div className="flex items-center gap-2">
                  {stageView === "video" && textLayoutDraft && !isExpired && (
                    <button
                      type="button"
                      onClick={() => setInteractiveEditMode((v) => !v)}
                      className={`rounded-full px-3 py-1 font-mono text-[10px] font-semibold transition-colors ${
                        interactiveEditMode
                          ? "bg-[#E54826] text-white"
                          : "bg-white/10 text-[#FCFBF8]/85 hover:bg-white/20"
                      }`}
                    >
                      {interactiveEditMode ? "Exit Text Drag" : "Edit Text & Position"}
                    </button>
                  )}
                  <span className="font-mono text-xs tabular-nums text-[#FCFBF8]/75">
                    {formatDurationMMSS(selectedClip.duration_sec)}
                  </span>
                </div>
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
                  <DepthPreviewPlayer
                    depthProxyUrl={activeDepthProxyUrl}
                    cleanVideoUrl={activeCleanVideoUrl}
                    fallbackVideoUrl={activeVideoUrl}
                    isDepthTemplate={isDepthTemplate}
                    template={activeTemplateSpec}
                    templates={templates}
                    variant={selectedVariant}
                    beats={heroBeatsDraft}
                    heroYOffset={heroYOffset}
                    heroScale={heroScale}
                    choke={choke}
                    feather={feather}
                    depthRenderMode={depthRenderMode}
                    showSafeZones={showSafeZones}
                    interactiveEditMode={interactiveEditMode}
                    textLayout={textLayoutDraft}
                    sceneLayoutMap={activeSceneLayoutMap}
                    selectedItemId={selectedCue?.id || null}
                    onSelectItem={(id, kind) => setSelectedCue({ id, kind })}
                    onUpdateCuePosition={handleUpdateCuePosition}
                    brandOverrides={brandOverrides}
                    isMuted={isMuted}
                    onToggleMute={() => setIsMuted((m) => !m)}
                    fallbackVideoRef={videoRef}
                  />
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

              {!isExpired && (stageView === "thumb_text" || stageView === "thumb_clean") && (
                <div className="flex flex-wrap items-center justify-center gap-2">
                  <button
                    type="button"
                    disabled={generatingAiThumb || (selectedClip.thumbnail?.ai_generation_count || 0) >= 3}
                    onClick={() => void handleGenerateAiThumbnail()}
                    className="rounded-full bg-[#FCFBF8] px-3.5 py-1.5 font-mono text-[11px] font-semibold text-[#181715] shadow hover:bg-[#EAE5DC] disabled:opacity-50 inline-flex items-center gap-1.5"
                  >
                    {generatingAiThumb ? (
                      <Loader2 className="h-3 w-3 animate-spin text-[#E54826]" />
                    ) : (
                      <ImageIcon className="h-3 w-3 text-[#E54826]" />
                    )}
                    {generatingAiThumb
                      ? "Generating AI Cover…"
                      : `Generate AI Cover (${Math.max(0, 3 - (selectedClip.thumbnail?.ai_generation_count || 0))}/3 left)`}
                  </button>
                </div>
              )}

              {/* Decoupled Live Interactive Drag Controls + Bake HD Video */}
              {!isExpired && interactiveEditMode && textLayoutDraft && (
                <div className="w-full max-w-[330px] rounded-2xl bg-[#23211E] border border-white/10 p-3.5 space-y-3 text-[#FCFBF8]">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-mono font-semibold text-[#FEF08A]">
                      {selectedCue
                        ? selectedCue.kind === "depth"
                          ? `Depth Beat (${selectedCue.id})`
                          : selectedCue.kind === "hook"
                            ? "Top Hook Bar"
                            : selectedCue.kind === "emoji"
                              ? `Emoji (${activeSelectedEmoji?.shortcode || selectedCue.id})`
                              : `Caption (${selectedCue.id})`
                        : "Tap text, hook bar, or emoji"}
                    </span>
                    <span className="font-mono text-[10px] text-[#FCFBF8]/65">
                      {savingTextLayout
                        ? "Saving…"
                        : textLayoutDirty
                          ? "Layout ready to bake"
                          : "Saved"}
                    </span>
                  </div>

                  {/* Quick toggles: Hook Bar + Progress Bar + Noto Emoji Picker */}
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={handleSelectOrEnableHookBar}
                      className={`rounded-lg px-2 py-1 font-mono text-[10px] font-semibold transition-colors ${
                        selectedCue?.kind === "hook"
                          ? "bg-[#E54826] text-white"
                          : "bg-white/10 text-[#FCFBF8]/80 hover:bg-white/20"
                      }`}
                    >
                      Hook Bar
                    </button>
                    <button
                      type="button"
                      onClick={handleToggleProgressBar}
                      className={`rounded-lg px-2 py-1 font-mono text-[10px] font-semibold transition-colors ${
                        (textLayoutDraft.progress_bar_enabled ?? true)
                          ? "bg-[#168457] text-white"
                          : "bg-white/10 text-[#FCFBF8]/65 hover:bg-white/20"
                      }`}
                    >
                      Progress Bar {(textLayoutDraft.progress_bar_enabled ?? true) ? "ON" : "OFF"}
                    </button>
                    {notoEmojis.length > 0 && (
                      <select
                        value=""
                        onChange={(e) => {
                          if (e.target.value) handleAddEmojiOverlay(e.target.value);
                        }}
                        aria-label="Add Noto Color Emoji PNG"
                        className="rounded-lg bg-white/10 px-2 py-1 font-mono text-[10px] text-[#FCFBF8] outline-none hover:bg-white/20"
                      >
                        <option value="" className="bg-[#171614]">
                          + Add Emoji PNG…
                        </option>
                        {notoEmojis.slice(0, 30).map((em) => (
                          <option key={em.shortcode} value={em.shortcode} className="bg-[#171614]">
                            {em.shortcode}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>

                  {/* Emoji quick strip when clip has overlays */}
                  {(textLayoutDraft.emoji_overlays?.length || 0) > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {(textLayoutDraft.emoji_overlays || []).map((em) => (
                        <button
                          key={em.id}
                          type="button"
                          onClick={() => setSelectedCue({ id: em.id, kind: "emoji" })}
                          className={`inline-flex items-center gap-1 rounded-lg px-2 py-0.5 font-mono text-[10px] ${
                            selectedCue?.id === em.id
                              ? "bg-[#FEF08A]/25 text-[#FEF08A] ring-1 ring-[#FEF08A]/60"
                              : "bg-white/10 text-[#FCFBF8]/80"
                          }`}
                        >
                          <img
                            src={emojiPngUrl(em.shortcode)}
                            alt={em.shortcode}
                            className="h-3.5 w-3.5 object-contain"
                          />
                          {em.start_sec.toFixed(1)}s
                        </button>
                      ))}
                    </div>
                  )}

                  {activeSelectedCueObj && (
                    <div className="space-y-2.5 text-xs">
                      <input
                        type="text"
                        value={activeSelectedCueObj.lines.join(" | ")}
                        onChange={(e) =>
                          handleUpdateSelectedCueProps({
                            lines: e.target.value
                              .split("|")
                              .map((s) => s.trim())
                              .filter(Boolean),
                          })
                        }
                        placeholder="Line 1 | Line 2"
                        className="w-full rounded-xl bg-[#171614] border border-white/15 px-3 py-1.5 text-xs text-[#FCFBF8] outline-none focus:border-[#E54826]"
                      />
                      <div className="grid grid-cols-2 gap-2 text-[11px]">
                        <label className="space-y-1">
                          <span className="flex justify-between font-mono text-[10px] text-[#FCFBF8]/70">
                            <span>Scale</span>
                            <span>{(activeSelectedCueObj.scale || 1).toFixed(2)}x</span>
                          </span>
                          <input
                            type="range"
                            min={0.6}
                            max={1.8}
                            step={0.05}
                            value={activeSelectedCueObj.scale || 1}
                            onChange={(e) =>
                              handleUpdateSelectedCueProps({
                                scale: parseFloat(e.target.value),
                              })
                            }
                            className="w-full accent-[#E54826]"
                          />
                        </label>
                        <label className="space-y-1">
                          <span className="flex justify-between font-mono text-[10px] text-[#FCFBF8]/70">
                            <span>Rotate</span>
                            <span>{Math.round(activeSelectedCueObj.rotation_deg || 0)}°</span>
                          </span>
                          <input
                            type="range"
                            min={-25}
                            max={25}
                            step={1}
                            value={activeSelectedCueObj.rotation_deg || 0}
                            onChange={(e) =>
                              handleUpdateSelectedCueProps({
                                rotation_deg: parseFloat(e.target.value),
                              })
                            }
                            className="w-full accent-[#E54826]"
                          />
                        </label>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <button
                          type="button"
                          onClick={() => handleUpdateSelectedCueProps({ x_px: 540 })}
                          className="rounded-lg bg-white/10 px-2.5 py-1 font-mono text-[10px] hover:bg-white/20"
                        >
                          Snap Center
                        </button>
                        <button
                          type="button"
                          onClick={() => handleUpdateSelectedCueProps({ resetToAi: true })}
                          className="rounded-lg bg-white/10 px-2.5 py-1 font-mono text-[10px] hover:bg-white/20"
                        >
                          Reset to AI
                        </button>
                      </div>
                    </div>
                  )}

                  {activeSelectedHookBar && (
                    <div className="space-y-2 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <select
                          value={activeSelectedHookBar.style}
                          onChange={(e) =>
                            handleUpdateSelectedCueProps({
                              hookStyle: e.target.value as HookBarStyle,
                            })
                          }
                          className="rounded-lg bg-[#171614] border border-white/15 px-2.5 py-1 font-mono text-[10px] text-[#FCFBF8]"
                        >
                          <option value="shamani_dark">Shamani Dark</option>
                          <option value="vermilion_pill">Vermilion Pill</option>
                          <option value="minimal_paper">Minimal Paper</option>
                        </select>
                        <label className="inline-flex items-center gap-1.5 font-mono text-[10px] text-[#FCFBF8]/80">
                          <input
                            type="checkbox"
                            checked={activeSelectedHookBar.enabled}
                            onChange={(e) =>
                              handleUpdateSelectedCueProps({ hookEnabled: e.target.checked })
                            }
                            className="accent-[#E54826]"
                          />
                          Visible
                        </label>
                      </div>
                      <input
                        type="text"
                        value={activeSelectedHookBar.kicker}
                        onChange={(e) =>
                          handleUpdateSelectedCueProps({ kicker: e.target.value })
                        }
                        placeholder="Kicker (e.g. PODCAST)"
                        className="w-full rounded-xl bg-[#171614] border border-white/15 px-3 py-1 text-[11px] text-[#FCFBF8] outline-none focus:border-[#E54826]"
                      />
                      <input
                        type="text"
                        value={activeSelectedHookBar.title}
                        onChange={(e) =>
                          handleUpdateSelectedCueProps({ title: e.target.value })
                        }
                        placeholder="Top Hook Title"
                        className="w-full rounded-xl bg-[#171614] border border-white/15 px-3 py-1.5 text-xs text-[#FCFBF8] outline-none focus:border-[#E54826]"
                      />
                      <div className="flex flex-wrap gap-1.5">
                        <button
                          type="button"
                          onClick={() => handleUpdateSelectedCueProps({ x_px: 540, y_px: 330 })}
                          className="rounded-lg bg-white/10 px-2.5 py-1 font-mono text-[10px] hover:bg-white/20"
                        >
                          Snap Top Center
                        </button>
                      </div>
                    </div>
                  )}

                  {activeSelectedEmoji && (
                    <div className="space-y-2 text-xs">
                      <label className="block space-y-1">
                        <span className="flex justify-between font-mono text-[10px] text-[#FCFBF8]/70">
                          <span>Emoji Size</span>
                          <span>{Math.round(activeSelectedEmoji.size_px)}px</span>
                        </span>
                        <input
                          type="range"
                          min={56}
                          max={160}
                          step={4}
                          value={activeSelectedEmoji.size_px}
                          onChange={(e) =>
                            handleUpdateSelectedCueProps({
                              size_px: parseFloat(e.target.value),
                            })
                          }
                          className="w-full accent-[#E54826]"
                        />
                      </label>
                      <div className="grid grid-cols-2 gap-2 font-mono text-[10px]">
                        <label className="space-y-0.5">
                          <span className="text-[#FCFBF8]/70">Start (s)</span>
                          <input
                            type="number"
                            step={0.1}
                            min={0}
                            value={activeSelectedEmoji.start_sec}
                            onChange={(e) =>
                              handleUpdateSelectedCueProps({
                                start_sec: Math.max(0, parseFloat(e.target.value) || 0),
                              })
                            }
                            className="w-full rounded-lg bg-[#171614] border border-white/15 px-2 py-1 text-[#FCFBF8]"
                          />
                        </label>
                        <label className="space-y-0.5">
                          <span className="text-[#FCFBF8]/70">End (s)</span>
                          <input
                            type="number"
                            step={0.1}
                            min={0.2}
                            value={activeSelectedEmoji.end_sec}
                            onChange={(e) =>
                              handleUpdateSelectedCueProps({
                                end_sec: Math.max(
                                  activeSelectedEmoji.start_sec + 0.2,
                                  parseFloat(e.target.value) || 0.5
                                ),
                              })
                            }
                            className="w-full rounded-lg bg-[#171614] border border-white/15 px-2 py-1 text-[#FCFBF8]"
                          />
                        </label>
                      </div>
                      <button
                        type="button"
                        onClick={() => handleRemoveEmojiOverlay(activeSelectedEmoji.id)}
                        className="inline-flex items-center gap-1 rounded-lg bg-[#E54826]/20 px-2.5 py-1 font-mono text-[10px] font-semibold text-[#FCA5A5] hover:bg-[#E54826]/35"
                      >
                        <Trash2 className="h-3 w-3" />
                        Remove Emoji
                      </button>
                    </div>
                  )}

                  <button
                    type="button"
                    disabled={bakingHd}
                    onClick={() => void handleBakeHd()}
                    className="w-full rounded-xl bg-[#E54826] px-4 py-2 text-xs font-bold text-white shadow hover:bg-[#d13f1f] disabled:opacity-60 flex items-center justify-center gap-2"
                  >
                    {bakingHd ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <RefreshCw className="h-3.5 w-3.5" />
                    )}
                    {bakingHd ? "Baking HD Video…" : "Bake HD Video"}
                  </button>
                </div>
              )}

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

              {/* Template Switcher & Fast Re-Render */}
              <div className="clay-well p-4 space-y-3">
                {activePlan && (
                  <div className="rounded-2xl border border-[#181715]/10 bg-[#FCFBF8] p-3.5 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-[#E54826]">
                        Director Plan • {activePlan.mode === "auto_preferred" ? "Multi-Pick Auto" : "Auto Director"}
                      </span>
                      <span className="font-mono text-[10px] text-[#5E5A53]">
                        {activePlan.detected_category} · {activePlan.detected_tone}
                      </span>
                    </div>
                    {activePlan.reasoning_summary && (
                      <p className="text-xs leading-relaxed text-[#181715]">
                        {activePlan.reasoning_summary}
                      </p>
                    )}
                    <div className="flex flex-wrap gap-1.5">
                      {activePlan.foreground_segments.map((seg, i) => (
                        <span
                          key={`${seg.template_id}-${i}`}
                          title={seg.reason || ""}
                          className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#181715]"
                        >
                          {seg.start_sec.toFixed(1)}–{seg.end_sec.toFixed(1)}s · {seg.role}: {seg.template_id}
                        </span>
                      ))}
                      {activePlan.depth_beats.map((b, i) => (
                        <span
                          key={`db-${i}`}
                          className="rounded-full bg-[#168457]/12 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#168457]"
                        >
                          Depth {b.start_sec.toFixed(1)}–{b.end_sec.toFixed(1)}s: “{b.text}”
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                <TemplatePickerGrid
                  compact
                  selectedTemplateId={selectedTemplateId}
                  onSelectTemplate={setSelectedTemplateId}
                  templateMode={templateMode}
                  onChangeTemplateMode={setTemplateMode}
                  preferredTemplateIds={preferredTemplateIds}
                  onChangePreferredTemplateIds={setPreferredTemplateIds}
                  planTier={planTier}
                  selectedVariant={selectedVariant}
                  onSelectVariant={setSelectedVariant}
                />
                <div className="flex justify-end">
                  <button
                    type="button"
                    disabled={rerenderingTemplate || isExpired}
                    onClick={() => void handleApplyTemplateAndRerender()}
                    className="clay-button clay-button-paper px-4 py-2 text-xs"
                  >
                    {rerenderingTemplate ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <RefreshCw className="h-3.5 w-3.5 text-[#E54826]" />
                    )}
                    {templateMode === "single"
                      ? "Apply Style & Re-Render"
                      : "Run Auto Director & Re-Render"}
                  </button>
                </div>
              </div>

              {/* Collapsible Warm Studio Craft "Adjust Depth & Style" 5-Slider Drawer */}
              <DepthStyleDrawer
                planTier={planTier}
                isDepthTemplate={isDepthTemplate}
                isExpired={isExpired}
                depthRenderMode={depthRenderMode}
                onChangeDepthRenderMode={setDepthRenderMode}
                heroYOffset={heroYOffset}
                onChangeHeroYOffset={setHeroYOffset}
                heroScale={heroScale}
                onChangeHeroScale={setHeroScale}
                feather={feather}
                onChangeFeather={setFeather}
                choke={choke}
                onChangeChoke={setChoke}
                showSafeZones={showSafeZones}
                onToggleSafeZones={() => setShowSafeZones((s) => !s)}
                brandOverrides={brandOverrides}
                onChangeBrandOverrides={setBrandOverrides}
                brandKits={brandKits}
                onSaveBrandKit={handleSaveBrandKit}
                onDeleteBrandKit={handleDeleteBrandKit}
                customFonts={customFonts}
                onUploadCustomFont={handleUploadCustomFont}
                onDeleteCustomFont={handleDeleteCustomFont}
                beats={heroBeatsDraft}
                words={selectedClip.manifest?.captions?.words || []}
                onToggleBeatWord={handleToggleBeatWord}
                onToggleExistingBeat={handleToggleExistingBeat}
                onRerenderHd={handleRerenderDepthAndStyle}
                rerendering={rerenderingDepth}
              />

              {/* Transcript Confidence Flagging & Trim-by-Text Editor */}
              {manifestDraft && (
                <div className="clay-well p-4 space-y-3">
                  <button
                    type="button"
                    onClick={() => setTranscriptOpen((o) => !o)}
                    className="flex w-full items-center justify-between text-left text-xs font-bold text-[#181715]"
                  >
                    <span>
                      Transcript Confidence &amp; Trim-by-Text
                      {(() => {
                        const low = (manifestDraft.captions?.words || []).filter(
                          (w) => typeof w.confidence === "number" && w.confidence < 0.75
                        ).length;
                        return low > 0 ? ` (${low} flagged)` : "";
                      })()}
                    </span>
                    <span className="font-mono text-[10px] font-semibold text-[#E54826]">
                      {transcriptOpen ? "Hide" : "Edit & Trim"}
                    </span>
                  </button>

                  {transcriptOpen && (
                    <TranscriptConfidenceEditor
                      compact
                      manifest={manifestDraft}
                      originalWords={selectedClip.manifest?.captions?.words}
                      onChangeManifest={setManifestDraft}
                      onApplyAndRerender={handleSaveTranscriptAndRerender}
                      applying={savingTranscript}
                      disabled={isExpired}
                    />
                  )}
                </div>
              )}

              {/* Wave 3: Dynamic Zooms, Cue SFX, Background Music & Smart Stock B-Roll */}
              {textLayoutDraft && (
                <div className="clay-well p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-bold text-[#181715]">
                      Polish FX &amp; Smart Stock B-Roll
                    </span>
                    <button
                      type="button"
                      disabled={bakingHd || isExpired}
                      onClick={() => void handleBakeHd()}
                      className="clay-button clay-button-paper px-3 py-1.5 text-[11px] disabled:opacity-50"
                    >
                      {bakingHd ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <RefreshCw className="h-3 w-3 text-[#E54826]" />
                      )}
                      {bakingHd ? "Baking FX…" : "Bake FX & B-Roll"}
                    </button>
                  </div>

                  <div className="flex flex-wrap items-center gap-4 text-xs">
                    <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={textLayoutDraft.fx?.enable_dynamic_zooms ?? true}
                        onChange={(e) =>
                          handleUpdatePolishFx({ enable_dynamic_zooms: e.target.checked })
                        }
                        className="accent-[#E54826]"
                      />
                      Dynamic Zooms
                    </label>
                    <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={textLayoutDraft.fx?.enable_sfx ?? true}
                        onChange={(e) =>
                          handleUpdatePolishFx({ enable_sfx: e.target.checked })
                        }
                        className="accent-[#E54826]"
                      />
                      Cue SFX
                    </label>
                    <label className="flex items-center gap-2 font-medium text-[#181715] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={textLayoutDraft.fx?.enable_broll ?? false}
                        onChange={(e) =>
                          handleUpdatePolishFx({ enable_broll: e.target.checked })
                        }
                        className="accent-[#E54826]"
                      />
                      Smart Stock B-Roll
                    </label>
                    <label className="flex items-center gap-2 font-medium text-[#181715]">
                      <span>Music:</span>
                      <select
                        value={textLayoutDraft.fx?.music_bed || "none"}
                        onChange={(e) =>
                          handleUpdatePolishFx({
                            music_bed: e.target.value as MusicBedType,
                          })
                        }
                        className="rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-2.5 py-1 text-xs text-[#181715]"
                      >
                        <option value="none">Off</option>
                        <option value="auto">Auto Subtle</option>
                        <option value="lofi_podcast">Lo-Fi Podcast</option>
                        <option value="tech_minimal">Tech Minimal</option>
                        <option value="cinematic_tension">Cinematic</option>
                      </select>
                    </label>
                  </div>

                  {(textLayoutDraft.broll_beats?.length || 0) > 0 && (
                    <div className="space-y-1.5 pt-1">
                      <p className="font-mono text-[10px] uppercase tracking-wider text-[#5E5A53]">
                        Accepted B-Roll Cutaways ({textLayoutDraft.broll_beats?.length})
                      </p>
                      <div className="flex flex-wrap gap-1.5">
                        {(textLayoutDraft.broll_beats || []).map((b) => (
                          <span
                            key={b.id}
                            className="inline-flex items-center gap-1.5 rounded-full border border-[#181715]/12 bg-[#FCFBF8] px-2.5 py-1 font-mono text-[11px] text-[#181715]"
                          >
                            <span>{b.query}</span>
                            <span className="text-[#5E5A53]">
                              {b.start_sec.toFixed(1)}–{b.end_sec.toFixed(1)}s
                            </span>
                            <span className="text-[#168457] font-semibold">
                              {b.score.toFixed(0)}/10
                            </span>
                            <button
                              type="button"
                              disabled={isExpired}
                              onClick={() => handleRemoveBrollBeat(b.id)}
                              aria-label={`Remove B-roll ${b.query}`}
                              className="ml-0.5 rounded-full px-1 text-[#5E5A53] hover:bg-[#E54826]/15 hover:text-[#E54826]"
                            >
                              ×
                            </button>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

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
              <div className="flex flex-wrap items-center gap-2.5 sm:gap-3 pt-1">
                <button
                  type="button"
                  disabled={isExpired || downloadingKey !== null}
                  onClick={() => void handleDownloadZip(false)}
                  className="clay-button clay-button-rec w-full sm:w-auto min-h-[44px] px-5 py-3 text-sm"
                >
                  {downloadingKey === "zip" ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Package className="h-4 w-4" />
                  )}
                  Download Full Kit (.zip)
                </button>

                {planTier !== "free" && (
                  <button
                    type="button"
                    disabled={isExpired || downloadingKey !== null || unlockingNle}
                    onClick={() => void handleUnlockAndDownloadNle()}
                    className="clay-button clay-button-paper px-4 py-3 text-xs border-[#E54826]/30"
                  >
                    {unlockingNle || downloadingKey === "nle_zip" ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-[#E54826]" />
                    ) : (
                      <Layers className="h-3.5 w-3.5 text-[#E54826]" />
                    )}
                    {selectedClip.nle_unlocked
                      ? "Pro NLE Kit (.zip)"
                      : "Unlock Pro NLE Kit (+5 cr)"}
                  </button>
                )}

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

          {/* Source Episode Pack (Chapters, Show Notes, LinkedIn, X Thread) */}
          {job.episode_pack && (
            <section className="clay-card p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <FileText className="h-4 w-4 text-[#E54826]" />
                  <h2 className="font-display text-base font-bold text-[#181715]">
                    Source Episode Pack
                  </h2>
                  <span className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#5E5A53]">
                    Chapters · Show Notes · LinkedIn · X
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setEpisodePackOpen((v) => !v)}
                  className="clay-pill px-3 py-1 font-mono text-[10px] font-semibold text-[#181715]"
                >
                  {episodePackOpen ? "Collapse" : "Expand"}
                </button>
              </div>

              {episodePackOpen && (
                <div className="grid gap-4 lg:grid-cols-3">
                  {/* YouTube Chapters */}
                  <div className="clay-well p-4 space-y-2.5">
                    <div className="flex items-center justify-between">
                      <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#5E5A53]">
                        YouTube Chapters
                      </p>
                      <button
                        type="button"
                        onClick={() =>
                          void handleCopy(
                            "ep_chapters",
                            (job.episode_pack?.youtube_chapters || [])
                              .map((c) => `${c.timestamp} ${c.title}`)
                              .join("\n")
                          )
                        }
                        className="clay-pill px-2.5 py-0.5 font-mono text-[10px] text-[#181715]"
                      >
                        {copiedKey === "ep_chapters" ? "Copied" : "Copy"}
                      </button>
                    </div>
                    <ul className="space-y-1 text-xs text-[#181715]">
                      {(job.episode_pack.youtube_chapters || []).map((ch, idx) => (
                        <li key={`${ch.timestamp}-${idx}`} className="flex gap-2">
                          <span className="font-mono text-[11px] font-semibold text-[#E54826] tabular-nums">
                            {ch.timestamp}
                          </span>
                          <span>{ch.title}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  {/* Show Notes & Key Takeaways */}
                  <div className="clay-well p-4 space-y-2.5">
                    <div className="flex items-center justify-between">
                      <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#5E5A53]">
                        Show Notes &amp; Takeaways
                      </p>
                      <button
                        type="button"
                        onClick={() =>
                          void handleCopy(
                            "ep_notes",
                            `${job.episode_pack?.show_notes || ""}\n\n${(
                              job.episode_pack?.key_takeaways || []
                            )
                              .map((t) => `- ${t}`)
                              .join("\n")}`.trim()
                          )
                        }
                        className="clay-pill px-2.5 py-0.5 font-mono text-[10px] text-[#181715]"
                      >
                        {copiedKey === "ep_notes" ? "Copied" : "Copy"}
                      </button>
                    </div>
                    <p className="text-xs leading-relaxed text-[#181715]">
                      {job.episode_pack.show_notes}
                    </p>
                    {(job.episode_pack.key_takeaways || []).length > 0 && (
                      <ul className="list-disc pl-4 space-y-1 text-xs text-[#5E5A53]">
                        {job.episode_pack.key_takeaways.map((tk, idx) => (
                          <li key={idx}>{tk}</li>
                        ))}
                      </ul>
                    )}
                  </div>

                  {/* LinkedIn & X Thread */}
                  <div className="clay-well p-4 space-y-3">
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#5E5A53]">
                          LinkedIn Post
                        </p>
                        <button
                          type="button"
                          onClick={() =>
                            void handleCopy("ep_li", job.episode_pack?.linkedin_post || "")
                          }
                          className="clay-pill px-2.5 py-0.5 font-mono text-[10px] text-[#181715]"
                        >
                          {copiedKey === "ep_li" ? "Copied" : "Copy"}
                        </button>
                      </div>
                      <p className="whitespace-pre-line text-xs text-[#181715]">
                        {job.episode_pack.linkedin_post}
                      </p>
                    </div>

                    {(job.episode_pack.x_thread || []).length > 0 && (
                      <div className="space-y-1.5 border-t border-[#181715]/10 pt-2.5">
                        <div className="flex items-center justify-between">
                          <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#5E5A53]">
                            X Thread ({job.episode_pack.x_thread.length})
                          </p>
                          <button
                            type="button"
                            onClick={() =>
                              void handleCopy(
                                "ep_x",
                                (job.episode_pack?.x_thread || []).join("\n\n")
                              )
                            }
                            className="clay-pill px-2.5 py-0.5 font-mono text-[10px] text-[#181715]"
                          >
                            {copiedKey === "ep_x" ? "Copied" : "Copy"}
                          </button>
                        </div>
                        <ol className="space-y-1 text-xs text-[#5E5A53]">
                          {job.episode_pack.x_thread.map((post, idx) => (
                            <li key={idx}>
                              <span className="font-mono text-[10px] font-bold text-[#181715]">
                                {idx + 1}/
                              </span>{" "}
                              {post}
                            </li>
                          ))}
                        </ol>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </section>
          )}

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
                      className={`clay-card flex shrink-0 items-center gap-3 p-2.5 text-left transition-all w-56 sm:w-64 ${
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
