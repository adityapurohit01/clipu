"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  ChevronDown,
  Clapperboard,
  Clock,
  Copy,
  Download,
  Edit3,
  Eye,
  FileText,
  Film,
  Loader2,
  Package,
  Redo2,
  RefreshCw,
  RotateCcw,
  ScanFace,
  Sliders,
  Sparkles,
  Trash2,
  Type,
  Undo2,
} from "lucide-react";
import {
  bakeClip,
  createBrandKit,
  deleteBrandKit,
  deleteCustomFont,
  disableTeaserIntro,
  downloadExportKitZip,
  downloadSignedAsset,
  emojiPngUrl,
  fetchProtectedAssetUrl,
  formatCopyForInstagram,
  formatCopyForYouTube,
  getClipNleKitStatus,
  getJob,
  getTemplates,
  listBrandKits,
  listCustomFonts,
  listNotoEmojis,
  mediaUrl,
  patchApprovalTable,
  rerenderClipWithTemplate,
  updateClipManifestAndRerender,
  upgradeClipNleKit,
  uploadCustomFont,
} from "@/lib/api";
import { BeforeAfterCompare } from "@/components/BeforeAfterCompare";
import { DepthPreviewPlayer } from "@/components/DepthPreviewPlayer";
import { getApprovalRowAgentSrc, getLookMascotSrc } from "@/lib/mascots";
import { DepthStyleDrawer } from "@/components/DepthStyleDrawer";
import { InteractiveItemKind } from "@/components/InteractiveStageOverlay";
import { MobileClipSheet } from "@/components/MobileClipSheet";
import { ProcessingStageTheater } from "@/components/ProcessingStageTheater";
import { StudioExportPanel } from "@/components/StudioExportPanel";
import { formatProcessDuration } from "@/lib/time";
import { TemplatePickerGrid } from "@/components/TemplatePickerGrid";
import { TranscriptConfidenceEditor } from "@/components/TranscriptConfidenceEditor";
import { useClipStudioState } from "@/hooks/useClipStudioState";
import { useAuth } from "@/lib/supabase";
import {
  ApprovalRow,
  BrandKit,
  CaptionTemplateSpec,
  ClipManifest,
  ClipSummary,
  CustomFontItem,
  DepthRenderMode,
  EmojiOverlaySpec,
  HookBarLayout,
  HookBarStyle,
  JobRecord,
  MusicBedType,
  NleKitStatusResponse,
  PolishFxConfig,
  TemplateMode,
  WordItem,
} from "@/types/manifest";

type MobileTab = "clips" | "director" | "transcript" | "polish" | "export";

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
  const [stageView, setStageView] = useState<"video" | "compare" | "thumb_text" | "thumb_clean">("video");
  const [copyTab, setCopyTab] = useState<"youtube" | "instagram">("youtube");
  const [includeCredit, setIncludeCredit] = useState(true);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Mobile Studio Navigation State (<1024px)
  const [mobileTab, setMobileTab] = useState<MobileTab>("director");
  const [mobileClipSheetOpen, setMobileClipSheetOpen] = useState(false);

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

  // Depth Preview & 5-Slider Drawer + Brand Kits + Pro NLE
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
  const [rerenderingDepth, setRerenderingDepth] = useState(false);
  const [unlockingNle, setUnlockingNle] = useState(false);
  const [nleStatus, setNleStatus] = useState<NleKitStatusResponse | null>(null);
  const nlePollTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [savingTranscript, setSavingTranscript] = useState(false);

  // Decoupled Live Interactive Drag-and-Slide Text Canvas & Deferred HD Bake
  const [interactiveEditMode, setInteractiveEditMode] = useState(false);
  const [captionDragSyncMode, setCaptionDragSyncMode] = useState<"all" | "following" | "single">("all");
  const [selectedCue, setSelectedCue] = useState<{ id: string; kind: InteractiveItemKind } | null>(
    null
  );
  const [bakingHd, setBakingHd] = useState(false);
  const [criticDrawerOpen, setCriticDrawerOpen] = useState(false);
  const [disablingTeaser, setDisablingTeaser] = useState(false);
  const [approvalRows, setApprovalRows] = useState<ApprovalRow[]>([]);
  const [savingApproval, setSavingApproval] = useState(false);
  const [approvalNeedsMatte, setApprovalNeedsMatte] = useState(false);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const syncedApprovalClipRef = useRef<string>("");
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
          if (cancelled || !blobUrl) return;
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

  // Clean up NLE poll timer on unmount
  useEffect(() => {
    return () => {
      if (nlePollTimerRef.current) clearInterval(nlePollTimerRef.current);
    };
  }, []);

  const clips: ClipSummary[] = job?.clips || [];
  const selectedClip: ClipSummary | null = clips[selectedIndex] ?? clips[0] ?? null;
  const resolvedJobId = job?.id || job?.job_id || jobId;

  const studioState = useClipStudioState({
    jobId: resolvedJobId,
    clipId: selectedClip?.clip_id || "",
    initialTextLayout:
      selectedClip?.text_layout || selectedClip?.manifest?.text_layout || null,
    initialManifest: selectedClip?.manifest || null,
    initialHeroBeats: selectedClip?.manifest?.depth_hero_beats || [],
    initialRenderState: selectedClip?.render_state || "preview_ready",
    clipKey: `${selectedClip?.clip_id || "none"}:${selectedClip?.render_version ?? 0}`,
  });

  const {
    textLayoutDraft,
    manifestDraft,
    heroBeatsDraft,
    renderState,
    setRenderState,
    savingTextLayout,
    textLayoutDirty,
    setTextLayoutDirty,
    showPersonMap,
    setShowPersonMap,
    canUndo,
    canRedo,
    undo,
    redo,
    beginDragGesture,
    endDragGesture,
    updateTextLayout,
    updateManifest,
    updateHeroBeats,
  } = studioState;

  // Sync Words & Scenes approval rows when switching clips (must execute unconditionally before early returns)
  useEffect(() => {
    const cid = selectedClip?.clip_id || "";
    if (!cid) {
      syncedApprovalClipRef.current = "";
      setApprovalRows([]);
      setApprovalNeedsMatte(false);
      return;
    }
    if (syncedApprovalClipRef.current === cid) return;
    syncedApprovalClipRef.current = cid;
    setApprovalRows(selectedClip?.approval_table || []);
    setApprovalNeedsMatte(false);
  }, [selectedClip]);

  useEffect(() => {
    if (nlePollTimerRef.current) {
      clearInterval(nlePollTimerRef.current);
      nlePollTimerRef.current = null;
    }
    setNleStatus(null);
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

      const tl = selectedClip.text_layout || selectedClip.manifest?.text_layout || null;
      if (tl?.foreground_cues?.length) {
        setSelectedCue({ id: tl.foreground_cues[0].id, kind: "fg" });
      } else if (tl?.depth_beats?.length) {
        setSelectedCue({ id: tl.depth_beats[0].id, kind: "depth" });
      } else {
        setSelectedCue(null);
      }
      const ov = (selectedClip.manifest?.captions?.template_overrides || {}) as Record<
        string,
        unknown
      >;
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
      if (e.metaKey || e.ctrlKey) return;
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

  function matchesFgSyncTarget(
    cueId: string,
    cueIdx: number,
    targetId: string,
    targetIdx: number
  ): boolean {
    if (captionDragSyncMode === "all") return true;
    if (captionDragSyncMode === "following") return targetIdx >= 0 ? cueIdx >= targetIdx : cueId === targetId;
    return cueId === targetId;
  }

  function handleUpdateCuePosition(
    id: string,
    kind: InteractiveItemKind,
    xPx: number,
    yPx: number
  ) {
    if (!textLayoutDraft) return;
    if (kind === "fg") {
      updateTextLayout(
        (prev) => {
          if (!prev) return prev;
          const targetIdx = prev.foreground_cues.findIndex((c) => c.id === id);
          return {
            ...prev,
            foreground_cues: prev.foreground_cues.map((c, idx) =>
              matchesFgSyncTarget(c.id, idx, id, targetIdx)
                ? { ...c, x_px: xPx, y_px: yPx, is_user_overridden: true }
                : c
            ),
          };
        },
        { isDragging: true }
      );
    } else if (kind === "depth") {
      updateTextLayout(
        (prev) =>
          prev
            ? {
                ...prev,
                depth_beats: prev.depth_beats.map((b) =>
                  b.id === id ? { ...b, x_px: xPx, y_px: yPx, is_user_overridden: true } : b
                ),
              }
            : prev,
        { isDragging: true }
      );
    } else if (kind === "hook" && textLayoutDraft.hook_bar) {
      updateTextLayout(
        (prev) =>
          prev && prev.hook_bar
            ? {
                ...prev,
                hook_bar: {
                  ...prev.hook_bar,
                  x_px: xPx,
                  y_px: yPx,
                  is_user_overridden: true,
                },
              }
            : prev,
        { isDragging: true }
      );
    } else if (kind === "emoji") {
      updateTextLayout(
        (prev) =>
          prev
            ? {
                ...prev,
                emoji_overlays: (prev.emoji_overlays || []).map((em) =>
                  em.id === id ? { ...em, x_px: xPx, y_px: yPx, is_user_overridden: true } : em
                ),
              }
            : prev,
        { isDragging: true }
      );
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
      updateTextLayout((prev) => {
        if (!prev) return prev;
        const targetIdx = prev.foreground_cues.findIndex((c) => c.id === selectedCue.id);
        return {
          ...prev,
          foreground_cues: prev.foreground_cues.map((c, idx) => {
            const isExactTarget = c.id === selectedCue.id;
            const isSyncTarget = matchesFgSyncTarget(c.id, idx, selectedCue.id, targetIdx);
            if (!isExactTarget && !isSyncTarget) return c;
            if (patch.resetToAi && isSyncTarget) {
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
              ...(isExactTarget && patch.lines !== undefined ? { lines: patch.lines } : {}),
              ...(isSyncTarget && patch.scale !== undefined ? { scale: patch.scale } : {}),
              ...(isSyncTarget && patch.rotation_deg !== undefined ? { rotation_deg: patch.rotation_deg } : {}),
              ...(isSyncTarget && patch.x_px !== undefined ? { x_px: patch.x_px } : {}),
              ...(isSyncTarget && patch.y_px !== undefined ? { y_px: patch.y_px } : {}),
              ...(isSyncTarget ? { is_user_overridden: true } : {}),
            };
          }),
        };
      });
    } else if (selectedCue.kind === "depth") {
      updateTextLayout((prev) =>
        prev
          ? {
              ...prev,
              depth_beats: prev.depth_beats.map((b) => {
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
            }
          : prev
      );
    } else if (selectedCue.kind === "hook" && textLayoutDraft.hook_bar) {
      if (patch.title !== undefined) {
        setHookDraft(patch.title);
      }
      updateTextLayout((prev) => {
        if (!prev?.hook_bar) return prev;
        const hb = prev.hook_bar;
        return {
          ...prev,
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
        };
      });
    } else if (selectedCue.kind === "emoji") {
      updateTextLayout((prev) =>
        prev
          ? {
              ...prev,
              emoji_overlays: (prev.emoji_overlays || []).map((em) =>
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
            }
          : prev
      );
    }
  }

  function handleResetStagePositions() {
    if (!textLayoutDraft) return;
    updateTextLayout((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        foreground_cues: prev.foreground_cues.map((c) => ({
          ...c,
          x_px: c.ai_x_px,
          y_px: c.ai_y_px,
          scale: 1.0,
          rotation_deg: 0.0,
          is_user_overridden: false,
        })),
        depth_beats: prev.depth_beats.map((b) => ({
          ...b,
          x_px: b.ai_x_px,
          y_px: b.ai_y_px,
          scale: 1.0,
          rotation_deg: 0.0,
          is_user_overridden: false,
        })),
        hook_bar: prev.hook_bar
          ? {
              ...prev.hook_bar,
              x_px: 540,
              y_px: 330,
              scale: 1.0,
              rotation_deg: 0.0,
              is_user_overridden: false,
            }
          : prev.hook_bar,
      };
    });
    setToast("Reset overlay positions to AI placement.");
  }

  function handleSelectOrEnableHookBar() {
    if (!textLayoutDraft || !selectedClip) return;
    if (!textLayoutDraft.hook_bar) {
      const nextHb: HookBarLayout = {
        enabled: true,
        kicker: (job?.source_channel_name || "HIGHLIGHT").slice(0, 24).toUpperCase(),
        title: (selectedClip.on_screen_hook || selectedClip.hook_title || "Watch this").slice(
          0,
          65
        ),
        x_px: 540,
        y_px: 330,
        scale: 1.0,
        rotation_deg: 0.0,
        style: "shamani_dark",
        is_user_overridden: true,
      };
      updateTextLayout((prev) => (prev ? { ...prev, hook_bar: nextHb } : prev));
    }
    setSelectedCue({ id: "hook_bar", kind: "hook" });
  }

  function handleToggleProgressBar() {
    if (!textLayoutDraft) return;
    updateTextLayout((prev) =>
      prev ? { ...prev, progress_bar_enabled: !(prev.progress_bar_enabled ?? true) } : prev
    );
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
    updateTextLayout((prev) =>
      prev ? { ...prev, emoji_overlays: [...(prev.emoji_overlays || []), newEmoji] } : prev
    );
    setSelectedCue({ id: newEmoji.id, kind: "emoji" });
  }

  function handleRemoveEmojiOverlay(id: string) {
    if (!textLayoutDraft) return;
    updateTextLayout((prev) =>
      prev
        ? { ...prev, emoji_overlays: (prev.emoji_overlays || []).filter((e) => e.id !== id) }
        : prev
    );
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
        ? {
            ...prev,
            custom_font_id: undefined,
            custom_font_object_key: undefined,
            font_name: "Anton",
          }
        : prev
    );
    setToast("Custom font deleted.");
  }

  function handleUpdatePolishFx(patch: Partial<PolishFxConfig>) {
    if (!textLayoutDraft) return;
    updateTextLayout((prev) => {
      if (!prev) return prev;
      const prevFx: PolishFxConfig = prev.fx || {
        enable_dynamic_zooms: true,
        enable_sfx: true,
        music_bed: "none",
        enable_broll: false,
      };
      return { ...prev, fx: { ...prevFx, ...patch } };
    });
  }

  function handleRemoveBrollBeat(beatId: string) {
    if (!textLayoutDraft) return;
    updateTextLayout((prev) =>
      prev
        ? { ...prev, broll_beats: (prev.broll_beats || []).filter((b) => b.id !== beatId) }
        : prev
    );
  }

  async function handleBakeHd() {
    if (!job || !selectedClip) return;
    setBakingHd(true);
    setRenderState("baking");
    setToast(null);
    try {
      const jidLocal = job.id || job.job_id || jobId;
      const res = await bakeClip(jidLocal, selectedClip.clip_id, textLayoutDraft);
      setTextLayoutDirty(false);
      setRenderState(res.render_state || "baked_current");
      await loadJob();
      setInteractiveEditMode(false);
      const modeLabel = res.used_fast_bake
        ? res.rematted_intervals.length > 0
          ? "Fast HD Bake (with incremental matting)"
          : "Instant Fast HD Bake (0s re-matting)"
        : "Full HD Render";
      setToast(`${modeLabel} complete (v${res.render_version}).`);
    } catch (err) {
      setRenderState("bake_failed");
      setToast(err instanceof Error ? err.message : "Failed to bake HD clip");
    } finally {
      setBakingHd(false);
    }
  }

  function buildMergedManifest(baseManifest?: ClipManifest | null): ClipManifest {
    const base = (baseManifest || manifestDraft || selectedClip!.manifest) as ClipManifest;
    const mergedOverrides: Record<string, unknown> = {
      ...(base?.captions?.template_overrides || {}),
      ...brandOverrides,
    };
    if (selectedTemplateId === "monument_kumar_depth") {
      mergedOverrides.variant = selectedVariant;
    }
    return {
      ...base,
      depth_render_mode: depthRenderMode,
      hero_y_offset: heroYOffset,
      hero_scale: heroScale,
      matte_choke_px: choke,
      matte_feather_px: feather,
      depth_hero_beats: heroBeatsDraft,
      ...(textLayoutDraft ? { text_layout: textLayoutDraft } : {}),
      captions: {
        ...base.captions,
        template_id: selectedTemplateId,
        template_overrides: mergedOverrides,
      },
    };
  }

  function applyReturnedManifestState(returned?: ClipManifest | null, nextRenderState?: string) {
    if (nextRenderState) {
      setRenderState(nextRenderState);
    }
    if (!returned) return;
    updateManifest(returned, { recordHistory: false });
    if (returned.depth_render_mode) {
      setDepthRenderMode(returned.depth_render_mode);
    }
    if (typeof returned.hero_y_offset === "number") {
      setHeroYOffset(returned.hero_y_offset);
    }
    if (typeof returned.hero_scale === "number") {
      setHeroScale(returned.hero_scale);
    }
    if (typeof returned.matte_feather_px === "number") {
      setFeather(returned.matte_feather_px);
    }
    if (typeof returned.matte_choke_px === "number") {
      setChoke(returned.matte_choke_px);
    }
  }

  async function handleSaveHookAndRerender() {
    if (!job || !selectedClip) return;
    setRerenderingHook(true);
    setToast(null);
    try {
      const merged = buildMergedManifest();
      const updatedManifest: ClipManifest = {
        ...merged,
        on_screen_hook: hookDraft.trim(),
        hook_title: hookDraft.trim() || merged.hook_title,
        show_hook_banner: Boolean(hookDraft.trim()),
      };
      const jid = job.id || job.job_id || jobId;
      const res = await updateClipManifestAndRerender(jid, selectedClip.clip_id, updatedManifest);
      applyReturnedManifestState(res.manifest ?? updatedManifest, res.render_state || "baked_current");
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

  // Async Pro NLE Kit (POST /nle-kit -> 202 Accepted -> Poll /nle-kit/status every 2s)
  async function handleStartOrDownloadNle() {
    if (!job || !selectedClip) return;
    const jidLocal = job.id || job.job_id || jobId;
    const cidLocal = selectedClip.clip_id;
    setUnlockingNle(true);
    setToast(null);
    try {
      const res = await upgradeClipNleKit(jidLocal, cidLocal);
      if (res.status === "ready") {
        await loadJob();
        await refreshBilling();
        setToast(
          res.credits_charged > 0
            ? `Pro NLE Kit unlocked (-${res.credits_charged} credits). Downloading ZIP…`
            : "Pro NLE Kit ready. Downloading ZIP…"
        );
        await downloadExportKitZip(jidLocal, cidLocal, undefined, true);
        setUnlockingNle(false);
        return;
      }

      setNleStatus({
        job_id: jidLocal,
        clip_id: cidLocal,
        status: "processing",
        nle_unlocked: res.nle_unlocked,
        nle_built_revision: 0,
        credits_charged: res.credits_charged,
        progress_pct: 5,
        message: "Generating luma matte…",
        bundle_url: res.bundle_url,
        files: res.files,
      });

      if (nlePollTimerRef.current) clearInterval(nlePollTimerRef.current);
      nlePollTimerRef.current = setInterval(async () => {
        try {
          const st = await getClipNleKitStatus(jidLocal, cidLocal);
          setNleStatus(st);
          if (st.status === "ready") {
            if (nlePollTimerRef.current) {
              clearInterval(nlePollTimerRef.current);
              nlePollTimerRef.current = null;
            }
            setUnlockingNle(false);
            await loadJob();
            await refreshBilling();
            setToast("Pro NLE Kit ready! Downloading ZIP…");
            await downloadExportKitZip(jidLocal, cidLocal, undefined, true);
          } else if (st.status === "failed") {
            if (nlePollTimerRef.current) {
              clearInterval(nlePollTimerRef.current);
              nlePollTimerRef.current = null;
            }
            setUnlockingNle(false);
            setToast(st.error || "Pro NLE Kit generation failed.");
          }
        } catch {
          // Keep polling on transient error
        }
      }, 2000);
    } catch (err) {
      setUnlockingNle(false);
      setToast(err instanceof Error ? err.message : "Failed to unlock Pro NLE Kit");
    }
  }

  function handleToggleBeatWord(w: WordItem) {
    const startKey = Math.round(w.start * 10);
    updateHeroBeats((prev) => {
      const idx = prev.findIndex((b) => Math.round(b.start_sec * 10) === startKey);
      if (idx >= 0) {
        return prev.filter((_, i) => i !== idx);
      }
      if (prev.length >= 6) return prev;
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
    updateHeroBeats((prev) =>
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
      const updatedManifest = buildMergedManifest();
      const res = await updateClipManifestAndRerender(
        jidLocal,
        selectedClip.clip_id,
        updatedManifest,
        true
      );
      applyReturnedManifestState(
        res.manifest ?? updatedManifest,
        res.render_state || "baked_current"
      );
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
      const updatedManifest = buildMergedManifest(manifestDraft);
      const res = await updateClipManifestAndRerender(
        jidLocal,
        selectedClip.clip_id,
        updatedManifest,
        true
      );
      applyReturnedManifestState(
        res.manifest ?? updatedManifest,
        res.render_state || "baked_current"
      );
      await loadJob();
      setToast("Transcript edits & Trim-by-Text applied to HD video.");
    } catch (err) {
      setToast(err instanceof Error ? err.message : "Failed to re-render transcript edits");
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
          <Link href="/dashboard" className="clay-button clay-button-paper min-h-[44px] px-5 py-2.5 text-xs">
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
  const processTimeText = !isActive
    ? formatProcessDuration(job.created_at, job.updated_at)
    : null;
  const titleText =
    job.source_title ||
    job.source_metadata?.source_title ||
    job.original_filename ||
    job.source_url ||
    job.source_value ||
    jid;

  const rawVideoUrl = mediaUrl(
    selectedClip?.preview_video_url ||
      (selectedClip?.render_state === "baked_current"
        ? selectedClip?.video_url
        : selectedClip?.preview_clean_video_url) ||
      selectedClip?.video_url
  );
  const rv = selectedClip?.render_version || 1;
  const activeVideoUrl = rawVideoUrl
    ? `${rawVideoUrl}${rawVideoUrl.includes("?") ? "&" : "?"}rv=${rv}`
    : "";
  const activeCleanVideoUrl = mediaUrl(selectedClip?.preview_clean_video_url);
  const activeDepthProxyUrl = mediaUrl(
    selectedClip?.preview_depth_proxy_url || selectedClip?.depth_proxy_url
  );
  const activeSceneLayoutMap =
    selectedClip?.scene_layout_map || selectedClip?.manifest?.scene_layout_map || null;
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
    selectedClip?.template_plan || selectedClip?.manifest?.captions?.template_plan || null;
  const activeDepthTplId = activePlan?.depth_beats?.[0]?.template_id || selectedTemplateId;
  const activeTemplateSpec =
    templates.find((t) => t.template_id === activeDepthTplId) ||
    templates.find((t) => t.template_id === selectedTemplateId) ||
    null;
  const isFacelessClip = ["explainer", "retro", "vox_collage"].includes(
    selectedClip?.look_preset || ""
  );
  const hasQueuedMograph = Boolean(
    !isFacelessClip &&
      Array.isArray(selectedClip?.manifest?.captions?.template_overrides?.mograph_cues) &&
      (selectedClip?.manifest?.captions?.template_overrides?.mograph_cues as unknown[]).length > 0
  );
  const isDepthTemplate =
    !isFacelessClip &&
    Boolean(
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
  const isWatermarkedClip = Boolean(
    selectedClip?.is_watermarked ?? selectedClip?.watermark ?? job.is_watermarked
  );
  const watermarkRect =
    selectedClip?.watermark_rect || textLayoutDraft?.watermark_rect || null;
  const confidenceAvailable = Boolean(
    selectedClip?.confidence_available ??
      manifestDraft?.captions?.confidence_available ??
      false
  );

  const ytCopy = selectedClip ? formatCopyForYouTube(selectedClip, includeCredit) : null;
  const igCopy = selectedClip ? formatCopyForInstagram(selectedClip, includeCredit) : "";
  const scrapedSet = new Set(
    (selectedClip?.scraped_tags_used || []).map((t) => t.toLowerCase())
  );

  // Shared Interactive Cue Controls Block (used in Desktop Stage & Mobile Polish tab)
  const interactiveCueControls = !isExpired && interactiveEditMode && textLayoutDraft && (
    <div className="w-full rounded-2xl bg-[#23211E] border border-white/10 p-3.5 space-y-3 text-[#FCFBF8]">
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
          {savingTextLayout ? "Saving…" : textLayoutDirty ? "Layout ready to bake" : "Saved"}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          onClick={handleSelectOrEnableHookBar}
          className={`min-h-[44px] lg:min-h-0 rounded-lg px-2.5 py-1 font-mono text-[11px] font-semibold transition-colors ${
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
          className={`min-h-[44px] lg:min-h-0 rounded-lg px-2.5 py-1 font-mono text-[11px] font-semibold transition-colors ${
            (textLayoutDraft.progress_bar_enabled ?? true)
              ? "bg-[#168457] text-white"
              : "bg-white/10 text-[#FCFBF8]/65 hover:bg-white/20"
          }`}
        >
          Progress {(textLayoutDraft.progress_bar_enabled ?? true) ? "ON" : "OFF"}
        </button>
        {notoEmojis.length > 0 && (
          <select
            value=""
            onChange={(e) => {
              if (e.target.value) handleAddEmojiOverlay(e.target.value);
            }}
            aria-label="Add Noto Color Emoji PNG"
            className="min-h-[44px] lg:min-h-0 rounded-lg bg-white/10 px-2.5 py-1 font-mono text-base sm:text-[11px] text-[#FCFBF8] outline-none hover:bg-white/20"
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

      {(textLayoutDraft.emoji_overlays?.length || 0) > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {(textLayoutDraft.emoji_overlays || []).map((em) => (
            <button
              key={em.id}
              type="button"
              onClick={() => setSelectedCue({ id: em.id, kind: "emoji" })}
              className={`inline-flex min-h-[44px] lg:min-h-0 items-center gap-1 rounded-lg px-2.5 py-1 font-mono text-[10px] ${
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
            className="w-full min-h-[44px] lg:min-h-0 rounded-xl bg-[#171614] border border-white/15 px-3 py-1.5 text-base sm:text-xs text-[#FCFBF8] outline-none focus:border-[#E54826]"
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
                  handleUpdateSelectedCueProps({ scale: parseFloat(e.target.value) })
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
                  handleUpdateSelectedCueProps({ rotation_deg: parseFloat(e.target.value) })
                }
                className="w-full accent-[#E54826]"
              />
            </label>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {selectedCue?.kind === "fg" && (
              <button
                type="button"
                onClick={() =>
                  setCaptionDragSyncMode((m) =>
                    m === "all" ? "following" : m === "following" ? "single" : "all"
                  )
                }
                title="Choose whether dragging/scaling applies to all captions, from here onward, or just this cue"
                className="min-h-[44px] lg:min-h-0 rounded-lg bg-[#168457]/25 border border-[#168457]/50 px-2.5 py-1 font-mono text-[10px] font-semibold text-[#86EFAC] hover:bg-[#168457]/40"
              >
                {captionDragSyncMode === "all"
                  ? "Sync: All Captions"
                  : captionDragSyncMode === "following"
                    ? "Sync: From Here →"
                    : "Sync: This Cue Only"}
              </button>
            )}
            <button
              type="button"
              onClick={() => handleUpdateSelectedCueProps({ x_px: 540 })}
              className="min-h-[44px] lg:min-h-0 rounded-lg bg-white/10 px-2.5 py-1 font-mono text-[10px] hover:bg-white/20"
            >
              Snap Center
            </button>
            <button
              type="button"
              onClick={() => handleUpdateSelectedCueProps({ resetToAi: true })}
              className="min-h-[44px] lg:min-h-0 rounded-lg bg-white/10 px-2.5 py-1 font-mono text-[10px] hover:bg-white/20"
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
                handleUpdateSelectedCueProps({ hookStyle: e.target.value as HookBarStyle })
              }
              className="min-h-[44px] lg:min-h-0 rounded-lg bg-[#171614] border border-white/15 px-2.5 py-1 font-mono text-base sm:text-[10px] text-[#FCFBF8]"
            >
              <option value="shamani_dark">Shamani Dark</option>
              <option value="vermilion_pill">Vermilion Pill</option>
              <option value="minimal_paper">Minimal Paper</option>
            </select>
            <label className="inline-flex min-h-[44px] lg:min-h-0 items-center gap-1.5 font-mono text-[10px] text-[#FCFBF8]/80">
              <input
                type="checkbox"
                checked={activeSelectedHookBar.enabled}
                onChange={(e) =>
                  handleUpdateSelectedCueProps({ hookEnabled: e.target.checked })
                }
                className="h-4 w-4 accent-[#E54826]"
              />
              Visible
            </label>
          </div>
          <input
            type="text"
            value={activeSelectedHookBar.kicker}
            onChange={(e) => handleUpdateSelectedCueProps({ kicker: e.target.value })}
            placeholder="Kicker (e.g. PODCAST)"
            className="w-full min-h-[44px] lg:min-h-0 rounded-xl bg-[#171614] border border-white/15 px-3 py-1 text-base sm:text-[11px] text-[#FCFBF8] outline-none focus:border-[#E54826]"
          />
          <input
            type="text"
            value={activeSelectedHookBar.title}
            onChange={(e) => handleUpdateSelectedCueProps({ title: e.target.value })}
            placeholder="Top Hook Title"
            className="w-full min-h-[44px] lg:min-h-0 rounded-xl bg-[#171614] border border-white/15 px-3 py-1.5 text-base sm:text-xs text-[#FCFBF8] outline-none focus:border-[#E54826]"
          />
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
                handleUpdateSelectedCueProps({ size_px: parseFloat(e.target.value) })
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
                className="w-full min-h-[44px] lg:min-h-0 rounded-lg bg-[#171614] border border-white/15 px-2 py-1 text-base sm:text-xs text-[#FCFBF8]"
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
                className="w-full min-h-[44px] lg:min-h-0 rounded-lg bg-[#171614] border border-white/15 px-2 py-1 text-base sm:text-xs text-[#FCFBF8]"
              />
            </label>
          </div>
          <button
            type="button"
            onClick={() => handleRemoveEmojiOverlay(activeSelectedEmoji.id)}
            className="inline-flex min-h-[44px] lg:min-h-0 items-center gap-1 rounded-lg bg-[#E54826]/20 px-2.5 py-1 font-mono text-[10px] font-semibold text-[#FCA5A5] hover:bg-[#E54826]/35"
          >
            <Trash2 className="h-3 w-3" />
            Remove Emoji
          </button>
        </div>
      )}
    </div>
  );

  // Shared Editorial Brain: Critic Pill, Disable Teaser, & Pre-Bake Words & Scenes Approval Table
  const editorialSection = selectedClip && (
    <div className="space-y-3">
      {hasQueuedMograph && renderState === "preview_ready" && (
        <div className="rounded-xl border border-[#168457]/25 bg-[#168457]/8 px-3.5 py-2 text-[11px] font-medium text-[#181715]">
          Full motion graphics &amp; virtual studio render on <strong>Bake HD</strong> ({selectedClip.look_preset}).
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2">
        {selectedClip.editorial_genre && (
          <span className="inline-flex items-center gap-1 rounded-full border border-[#181715]/15 bg-[#EAE5DC] px-2.5 py-1 font-mono text-[10px] font-bold uppercase text-[#181715]">
            {selectedClip.editorial_genre.replace(/_/g, " ")}
          </span>
        )}
        {selectedClip.look_preset && selectedClip.look_preset !== "classic" && (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#181715] pl-1.5 pr-2.5 py-1 font-mono text-[10px] font-bold uppercase text-[#FCFBF8]">
            <img
              src={getLookMascotSrc(selectedClip.look_preset)}
              alt={`${selectedClip.look_preset} look`}
              className="h-5 w-5 object-contain"
            />
            Look: {selectedClip.look_preset}
          </span>
        )}
        {selectedClip.critic_scorecard?.pass_a && (
          <button
            type="button"
            onClick={() => setCriticDrawerOpen((o) => !o)}
            className="inline-flex items-center gap-1.5 min-h-[36px] rounded-full border border-[#181715]/15 bg-[#FCFBF8] pl-1.5 pr-3 py-1 font-mono text-[10px] font-bold text-[#181715] hover:bg-[#EAE5DC]"
          >
            <img src="/mascots/agents/camera.webp" alt="Critic Agent" className="h-5 w-5 object-contain" />
            Critic {Number(selectedClip.critic_scorecard.pass_b?.overall_score ?? selectedClip.critic_scorecard.pass_a.overall_score ?? 0).toFixed(1)}/10{" "}
            {criticDrawerOpen ? "▲" : "▼"}
          </button>
        )}
        {selectedClip.has_teaser_intro && !isExpired && (
          <button
            type="button"
            disabled={disablingTeaser}
            onClick={() => {
              setDisablingTeaser(true);
              void disableTeaserIntro(jid, selectedClip.clip_id)
                .then(() => {
                  setToast("Teaser intro removed — re-rendered from immutable source_clip.mp4.");
                  return loadJob();
                })
                .catch((err) => setToast(err instanceof Error ? err.message : "Failed to disable teaser intro"))
                .finally(() => setDisablingTeaser(false));
            }}
            className="min-h-[36px] rounded-full border border-[#E54826]/35 bg-[#E54826]/8 px-3 py-1 font-mono text-[10px] font-bold text-[#E54826] hover:bg-[#E54826]/15"
          >
            {disablingTeaser ? "Removing Teaser…" : "Disable Teaser Intro"}
          </button>
        )}
      </div>

      {criticDrawerOpen && selectedClip.critic_scorecard && (
        <div className="clay-well p-3.5 space-y-2 text-xs">
          {(["pass_a", "pass_b"] as const).map((stage) => {
            const sc = selectedClip.critic_scorecard?.[stage];
            if (!sc) return null;
            const mergedNotes = Array.from(
              new Set(
                [
                  ...(Array.isArray(sc.notes) ? sc.notes : []),
                  ...(Array.isArray(sc.lint_warnings) ? sc.lint_warnings : []),
                  ...(Array.isArray(sc.visual_notes) ? sc.visual_notes : []),
                ]
                  .map((s) => String(s || "").trim())
                  .filter(Boolean)
              )
            );
            return (
              <div key={stage} className="space-y-1">
                <p className="font-mono text-[10px] font-bold uppercase text-[#5E5A53]">
                  {stage === "pass_a" ? "Pass A · Pre-Render EDL" : "Pass B · Visual VLM"} ({Number(sc.overall_score ?? 0).toFixed(1)}/10)
                </p>
                <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                  <span>Hook {sc.axes?.hook ?? "—"}</span>
                  <span>Clarity {sc.axes?.clarity ?? "—"}</span>
                  <span>Pacing {sc.axes?.pacing ?? "—"}</span>
                  <span>Visual {sc.axes?.visual ?? "—"}</span>
                  <span>Brief {sc.axes?.brief_fit ?? "—"}</span>
                </div>
                {mergedNotes.length > 0 && (
                  <p className="text-[11px] text-[#5E5A53]">{mergedNotes.join(" · ")}</p>
                )}
              </div>
            );
          })}
        </div>
      )}

      {approvalRows.length > 0 && (
        <div className="clay-well p-3.5 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold text-[#181715]">
              Pre-Bake Words &amp; Scenes ({approvalRows.length})
            </span>
            {approvalNeedsMatte && (
              <span className="font-mono text-[10px] font-semibold text-[#D97706]">
                Incremental matte needed on Bake
              </span>
            )}
          </div>
          <div className="space-y-1.5 max-h-[240px] overflow-y-auto pr-1">
            {approvalRows.map((row, rIdx) => (
              <div key={row.id} className="flex flex-wrap items-center gap-2 rounded-xl bg-[#FCFBF8] border border-[#181715]/10 px-2.5 py-1.5">
                <input
                  type="checkbox"
                  checked={row.enabled}
                  onChange={(e) =>
                    setApprovalRows((prev) =>
                      prev.map((r, idx) => (idx === rIdx ? { ...r, enabled: e.target.checked } : r))
                    )
                  }
                  className="h-4 w-4 accent-[#E54826]"
                />
                <span className="font-mono text-[10px] text-[#5E5A53] shrink-0">{row.time_range}</span>
                <span className="inline-flex items-center gap-1 rounded bg-[#EAE5DC] px-1.5 py-0.5 font-mono text-[9px] text-[#181715] shrink-0">
                  <img
                    src={getApprovalRowAgentSrc(row.kind)}
                    alt={row.kind}
                    className="h-4 w-4 object-contain"
                  />
                  {row.kind}
                </span>
                <input
                  type="text"
                  value={row.text}
                  onChange={(e) =>
                    setApprovalRows((prev) =>
                      prev.map((r, idx) => (idx === rIdx ? { ...r, text: e.target.value } : r))
                    )
                  }
                  className="flex-1 min-w-[120px] min-h-[36px] rounded-lg border border-[#181715]/12 bg-white px-2 py-1 text-base sm:text-xs text-[#181715]"
                />
              </div>
            ))}
          </div>
          <button
            type="button"
            disabled={savingApproval || isExpired}
            onClick={() => {
              setSavingApproval(true);
              void patchApprovalTable(jid, selectedClip.clip_id, {
                rows: approvalRows.map((r) => ({
                  id: r.id,
                  text: r.text,
                  start: r.start,
                  end: r.end,
                  enabled: r.enabled,
                })),
              })
                .then((res) => {
                  setApprovalRows(res.approval_table || []);
                  setApprovalNeedsMatte(res.needs_incremental_matte);
                  setToast("Words & Scenes saved — dragged positions preserved cleanly.");
                  return loadJob();
                })
                .catch((err) => setToast(err instanceof Error ? err.message : "Failed saving approval edits"))
                .finally(() => setSavingApproval(false));
            }}
            className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-3.5 py-2 text-xs"
          >
            {savingApproval ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5 text-[#168457]" />}
            <span>Save Words &amp; Scenes (Preserves Canvas Positions)</span>
          </button>
        </div>
      )}
    </div>
  );

  // Shared Hook Banner & Director Controls
  const directorSection = selectedClip && (
    <div className="space-y-4">
      {/* On-Screen Hook Banner */}
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <label className="flex items-center gap-1.5 text-xs font-semibold text-[#181715]">
            <Edit3 className="h-3.5 w-3.5 text-[#E54826]" />
            3.5s On-Screen Hook Banner
          </label>
          <span className="font-mono text-[10px] text-[#5E5A53]">{hookDraft.length}/55 chars</span>
        </div>
        <div className="flex flex-wrap gap-2">
          <input
            type="text"
            maxLength={80}
            value={hookDraft}
            onChange={(e) => setHookDraft(e.target.value)}
            placeholder="Opening hook text burned in for 3.5s…"
            className="flex-1 min-h-[44px] sm:min-h-0 min-w-[180px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2 text-base sm:text-xs text-[#181715] outline-none focus:border-[#E54826]"
          />
          <button
            type="button"
            disabled={rerenderingHook || isExpired}
            onClick={() => void handleSaveHookAndRerender()}
            className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-3.5 py-2 text-xs"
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

      {/* Template Switcher & Director Plan */}
      <div className="clay-well p-4 space-y-3">
        {activePlan && (
          <div className="rounded-2xl border border-[#181715]/10 bg-[#FCFBF8] p-3.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-[#E54826]">
                Director Plan •{" "}
                {activePlan.mode === "auto_preferred" ? "Multi-Pick Auto" : "Auto Director"}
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
              {(activePlan.foreground_segments || []).map((seg, i) => (
                <span
                  key={`${seg.template_id}-${i}`}
                  title={seg.reason || ""}
                  className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#181715]"
                >
                  {Number(seg.start_sec ?? 0).toFixed(1)}–{Number(seg.end_sec ?? 0).toFixed(1)}s · {seg.role}:{" "}
                  {seg.template_id}
                </span>
              ))}
              {(activePlan.depth_beats || []).map((b, i) => (
                <span
                  key={`db-${i}`}
                  className="rounded-full bg-[#168457]/12 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#168457]"
                >
                  Depth {Number(b.start_sec ?? 0).toFixed(1)}–{Number(b.end_sec ?? 0).toFixed(1)}s: “{b.text}”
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
            className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-4 py-2 text-xs"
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
    </div>
  );

  // Shared Platform Copy Section
  const platformCopySection = selectedClip && (
    <div className="clay-well p-4 space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-xl bg-[#EAE5DC] p-1">
          <button
            type="button"
            onClick={() => setCopyTab("youtube")}
            className={`min-h-[44px] sm:min-h-0 rounded-lg px-3 py-1 text-xs font-semibold transition-colors ${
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
            className={`min-h-[44px] sm:min-h-0 rounded-lg px-3 py-1 text-xs font-semibold transition-colors ${
              copyTab === "instagram"
                ? "bg-[#FCFBF8] text-[#181715] shadow-clay-sm"
                : "text-[#5E5A53]"
            }`}
          >
            Instagram Reels
          </button>
        </div>

        {selectedClip.credit_line && (
          <label className="flex min-h-[44px] sm:min-h-0 items-center gap-2 text-xs font-medium text-[#181715] cursor-pointer">
            <input
              type="checkbox"
              checked={includeCredit}
              onChange={(e) => setIncludeCredit(e.target.checked)}
              className="h-4 w-4 accent-[#E54826]"
            />
            Include Creator Credit
          </label>
        )}
      </div>

      {copyTab === "youtube" && ytCopy ? (
        <div className="space-y-3">
          <div>
            <p className="font-mono text-[10px] uppercase text-[#5E5A53]">YT Shorts Title</p>
            <p className="mt-0.5 text-sm font-bold text-[#181715]">{ytCopy.title}</p>
          </div>
          <div>
            <p className="font-mono text-[10px] uppercase text-[#5E5A53]">Description &amp; Tags</p>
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
            className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-3.5 py-2 text-xs"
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
            <p className="mt-0.5 whitespace-pre-line text-xs text-[#181715]">{igCopy}</p>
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
            className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-3.5 py-2 text-xs"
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
  );

  // Shared Polish FX & Depth Drawer
  const polishSection = selectedClip && (
    <div className="space-y-4">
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
              className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-3 py-1.5 text-[11px] disabled:opacity-50"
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
            <label className="flex min-h-[44px] sm:min-h-0 items-center gap-2 font-medium text-[#181715] cursor-pointer">
              <input
                type="checkbox"
                checked={textLayoutDraft.fx?.enable_dynamic_zooms ?? true}
                onChange={(e) =>
                  handleUpdatePolishFx({ enable_dynamic_zooms: e.target.checked })
                }
                className="h-4 w-4 accent-[#E54826]"
              />
              Dynamic Zooms
            </label>
            <label className="flex min-h-[44px] sm:min-h-0 items-center gap-2 font-medium text-[#181715] cursor-pointer">
              <input
                type="checkbox"
                checked={textLayoutDraft.fx?.enable_sfx ?? true}
                onChange={(e) => handleUpdatePolishFx({ enable_sfx: e.target.checked })}
                className="h-4 w-4 accent-[#E54826]"
              />
              Cue SFX
            </label>
            <label className="flex min-h-[44px] sm:min-h-0 items-center gap-2 font-medium text-[#181715] cursor-pointer">
              <input
                type="checkbox"
                checked={textLayoutDraft.fx?.enable_broll ?? false}
                onChange={(e) => handleUpdatePolishFx({ enable_broll: e.target.checked })}
                className="h-4 w-4 accent-[#E54826]"
              />
              Smart Stock B-Roll
            </label>
            <label className="flex items-center gap-2 font-medium text-[#181715]">
              <span>Music:</span>
              <select
                value={textLayoutDraft.fx?.music_bed || "none"}
                onChange={(e) =>
                  handleUpdatePolishFx({ music_bed: e.target.value as MusicBedType })
                }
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
                    <span className="text-[#168457] font-semibold">{Number(b.score ?? 0).toFixed(0)}/10</span>
                    <button
                      type="button"
                      disabled={isExpired}
                      onClick={() => handleRemoveBrollBeat(b.id)}
                      aria-label={`Remove B-roll ${b.query}`}
                      className="ml-0.5 rounded-full px-1.5 py-0.5 text-[#5E5A53] hover:bg-[#E54826]/15 hover:text-[#E54826]"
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
    </div>
  );

  // Shared Export Panel
  const exportSection = selectedClip && (
    <StudioExportPanel
      jobId={jid}
      clip={selectedClip}
      planTier={planTier}
      isExpired={isExpired}
      renderState={renderState}
      bakingHd={bakingHd}
      downloadingKey={downloadingKey}
      nleStatus={nleStatus}
      unlockingNle={unlockingNle}
      onBakeHd={handleBakeHd}
      onDownloadAsset={handleDownloadAsset}
      onDownloadZip={handleDownloadZip}
      onStartOrDownloadNle={handleStartOrDownloadNle}
      onRefreshClip={loadJob}
      onToast={(m) => setToast(m)}
    />
  );

  return (
    <>
      {/* ===================================================================== */}
      {/* NATIVE MOBILE VIDEO STUDIO (< 1024px) — 100dvh, zero vertical bloat   */}
      {/* ===================================================================== */}
      {selectedClip && (
        <div
          data-testid="mobile-studio-shell"
          className="lg:hidden fixed inset-0 z-40 flex flex-col h-[100dvh] overflow-hidden bg-[#F5F2EB]"
        >
          {/* 1. Compact Top Bar (48px) */}
          <header className="flex min-h-[52px] shrink-0 items-center justify-between gap-1.5 border-b border-[#181715]/10 bg-[#FCFBF8] px-2">
            <div className="flex items-center gap-1 min-w-0">
              <Link
                href="/dashboard"
                aria-label="Back to Studio"
                className="flex h-[44px] w-[44px] shrink-0 items-center justify-center rounded-xl text-[#181715] hover:bg-[#EAE5DC]"
              >
                <ArrowLeft className="h-4 w-4" />
              </Link>
              <button
                type="button"
                onClick={() => setMobileClipSheetOpen(true)}
                data-testid="mobile-clip-switcher-btn"
                className="clay-pill min-h-[44px] px-3 py-1 text-xs font-bold text-[#181715] truncate"
              >
                <span>
                  Clip {selectedIndex + 1}/{clips.length}
                </span>
                <ChevronDown className="h-3.5 w-3.5 text-[#5E5A53]" />
              </button>
            </div>

            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                disabled={!canUndo}
                onClick={undo}
                aria-label="Undo"
                className="flex h-[44px] w-[44px] items-center justify-center rounded-xl text-[#181715] hover:bg-[#EAE5DC] disabled:opacity-35"
              >
                <Undo2 className="h-4 w-4" />
              </button>
              <button
                type="button"
                disabled={!canRedo}
                onClick={redo}
                aria-label="Redo"
                className="flex h-[44px] w-[44px] items-center justify-center rounded-xl text-[#181715] hover:bg-[#EAE5DC] disabled:opacity-35"
              >
                <Redo2 className="h-4 w-4" />
              </button>
              <button
                type="button"
                disabled={bakingHd}
                onClick={() => {
                  if (renderState === "dirty_layout" || renderState === "preview_ready") {
                    void handleBakeHd();
                  } else {
                    setMobileTab("export");
                  }
                }}
                className="clay-button clay-button-rec min-h-[44px] px-3 text-xs font-bold"
              >
                {bakingHd ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : renderState === "dirty_layout" ? (
                  "Re-Bake"
                ) : (
                  "Export"
                )}
              </button>
            </div>
          </header>

          {/* 2. Center 9:16 Stage + Floating Pills + 44px Scrubber (max-h-[46dvh]) */}
          <div className="shrink-0 max-h-[46dvh] bg-[#171614] px-2.5 pt-2 pb-1.5 flex flex-col items-center justify-between border-b border-[#181715]/20">
            <div className="relative flex w-full items-center justify-center gap-2 min-h-0">
              {/* Centered 9:16 Stage sized cleanly inside <=36dvh */}
              <div className="w-full max-w-[185px] xs:max-w-[205px]">
                {isExpired ? (
                  <div className="aspect-[9/16] flex flex-col items-center justify-center rounded-2xl bg-[#23211E] p-4 text-center text-xs text-[#FCFBF8]/70">
                    Assets Expired
                  </div>
                ) : stageView === "compare" ? (
                  <BeforeAfterCompare
                    beforeUrl={activeCleanVideoUrl || activeVideoUrl}
                    afterUrl={activeVideoUrl}
                    beforeLabel="Raw Clean Plate"
                    afterLabel={`Final (${selectedClip.look_preset || "classic"})`}
                    accentHex={selectedClip.look_accent_color || "#F5C451"}
                  />
                ) : (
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
                    showPersonMap={showPersonMap}
                    interactiveEditMode={interactiveEditMode}
                    textLayout={textLayoutDraft}
                    sceneLayoutMap={activeSceneLayoutMap}
                    selectedItemId={selectedCue?.id || null}
                    onSelectItem={(id, kind) => setSelectedCue({ id, kind })}
                    onUpdateCuePosition={handleUpdateCuePosition}
                    onBeginDrag={beginDragGesture}
                    onEndDrag={endDragGesture}
                    isWatermarked={isWatermarkedClip}
                    watermarkRect={watermarkRect}
                    renderState={renderState}
                    durationSecHint={selectedClip.duration_sec}
                    brandOverrides={brandOverrides}
                    isMuted={isMuted}
                    onToggleMute={() => setIsMuted((m) => !m)}
                    fallbackVideoRef={videoRef}
                  />
                )}
              </div>

              {/* Compact Floating Stage Tool Rail (44x44 touch pills) */}
              {!isExpired && (
                <div className="flex flex-col gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={() => setShowPersonMap((v) => !v)}
                    aria-label="Toggle Person Map"
                    title="Person Map"
                    className={`flex h-[44px] w-[44px] flex-col items-center justify-center rounded-xl text-[9px] font-mono font-bold transition-colors ${
                      showPersonMap
                        ? "bg-[#38BDF8] text-[#171614]"
                        : "bg-[#23211E] text-[#FCFBF8]/80 border border-white/10"
                    }`}
                  >
                    <ScanFace className="h-4 w-4" />
                    <span>Map</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowSafeZones((v) => !v)}
                    aria-label="Toggle Safe Zones"
                    title="Safe Zones"
                    className={`flex h-[44px] w-[44px] flex-col items-center justify-center rounded-xl text-[9px] font-mono font-bold transition-colors ${
                      showSafeZones
                        ? "bg-[#168457] text-white"
                        : "bg-[#23211E] text-[#FCFBF8]/80 border border-white/10"
                    }`}
                  >
                    <Eye className="h-4 w-4" />
                    <span>Safe</span>
                  </button>
                  {textLayoutDraft && (
                    <button
                      type="button"
                      onClick={() => setInteractiveEditMode((v) => !v)}
                      aria-label="Toggle Text Drag"
                      title="Edit Text & Position"
                      className={`flex h-[44px] w-[44px] flex-col items-center justify-center rounded-xl text-[9px] font-mono font-bold transition-colors ${
                        interactiveEditMode
                          ? "bg-[#E54826] text-white"
                          : "bg-[#23211E] text-[#FCFBF8]/80 border border-white/10"
                      }`}
                    >
                      <Edit3 className="h-4 w-4" />
                      <span>Drag</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={handleResetStagePositions}
                    aria-label="Reset Overlay Positions"
                    title="Reset to AI"
                    className="flex h-[44px] w-[44px] flex-col items-center justify-center rounded-xl bg-[#23211E] text-[9px] font-mono font-bold text-[#FCFBF8]/80 border border-white/10"
                  >
                    <RotateCcw className="h-4 w-4" />
                    <span>Reset</span>
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* 3. Scrollable Bottom Inspector Panel */}
          <div className="flex-1 min-h-0 overflow-y-auto px-3 py-3 space-y-3">
            {toast && (
              <p className="rounded-xl bg-[#168457]/10 px-3 py-2 text-xs font-medium text-[#168457]">
                {toast}
              </p>
            )}

            {mobileTab === "clips" && (
              <div className="space-y-3">
                <div className="clay-card p-3.5 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[11px] font-bold text-[#E54826]">
                      YT {selectedClip.yt_shorts_score ?? selectedClip.virality_score} • IG{" "}
                      {selectedClip.ig_reels_score ?? selectedClip.virality_score}
                    </span>
                    <span className="font-mono text-[10px] text-[#5E5A53]">
                      {formatPlatformBadge(selectedClip.best_platform)}
                    </span>
                  </div>
                  <h2 className="font-display text-sm font-bold text-[#181715]">
                    {selectedClip.hook_title}
                  </h2>
                  <p className="text-xs text-[#5E5A53]">{selectedClip.virality_reason}</p>
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => setMobileClipSheetOpen(true)}
                    className="clay-button clay-button-paper min-h-[44px] flex-1 px-3 py-2 text-xs"
                  >
                    <Film className="h-3.5 w-3.5 text-[#E54826]" />
                    Switch Clip / Episode Pack
                  </button>
                  {!isExpired && (
                    <Link
                      href={`/jobs/${jid}/clips/${selectedClip.clip_id}`}
                      className="clay-button clay-button-paper min-h-[44px] px-3 py-2 text-xs"
                    >
                      <Sliders className="h-3.5 w-3.5 text-[#E54826]" />
                      Crop Editor
                    </Link>
                  )}
                </div>
              </div>
            )}

            {mobileTab === "director" && (
              <div className="space-y-3">
                {editorialSection}
                {interactiveCueControls}
                {directorSection}
              </div>
            )}

            {mobileTab === "transcript" && (
              <div className="space-y-4">
                {manifestDraft && (
                  <div className="clay-well p-3.5">
                    <TranscriptConfidenceEditor
                      compact
                      manifest={manifestDraft}
                      originalWords={selectedClip.manifest?.captions?.words}
                      confidenceAvailable={confidenceAvailable}
                      onChangeManifest={(next) => updateManifest(next)}
                      onApplyAndRerender={handleSaveTranscriptAndRerender}
                      applying={savingTranscript}
                      disabled={isExpired}
                    />
                  </div>
                )}
                {platformCopySection}
              </div>
            )}

            {mobileTab === "polish" && (
              <div className="space-y-3">
                {interactiveCueControls}
                {polishSection}
              </div>
            )}

            {mobileTab === "export" && exportSection}
          </div>

          {/* 4. Fixed 5-Tab Bottom Tool Dock (56px + safe-area-inset-bottom) */}
          <nav
            data-testid="mobile-5tab-dock"
            aria-label="Mobile Studio Tools"
            className="shrink-0 grid grid-cols-5 border-t border-[#181715]/10 bg-[#FCFBF8] px-1 pt-1 pb-[max(0.25rem,env(safe-area-inset-bottom))]"
          >
            {(
              [
                { id: "clips", label: "Clips", Icon: Film },
                { id: "director", label: "Director", Icon: Clapperboard },
                { id: "transcript", label: "Transcript", Icon: Type },
                { id: "polish", label: "Polish", Icon: Sparkles },
                { id: "export", label: "Export", Icon: Download },
              ] as const
            ).map(({ id, label, Icon }) => {
              const active = mobileTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setMobileTab(id)}
                  className={`flex min-h-[48px] min-w-[44px] flex-col items-center justify-center gap-0.5 rounded-xl px-1 py-1 text-[10px] font-semibold transition-colors ${
                    active
                      ? "bg-[#181715] text-[#FCFBF8]"
                      : "text-[#5E5A53] hover:text-[#181715]"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>

          <MobileClipSheet
            open={mobileClipSheetOpen}
            onClose={() => setMobileClipSheetOpen(false)}
            clips={clips}
            selectedIndex={selectedIndex}
            onSelectClip={setSelectedIndex}
            episodePack={job.episode_pack}
            copiedKey={copiedKey}
            onCopy={handleCopy}
          />
        </div>
      )}

      {/* ===================================================================== */}
      {/* DESKTOP STUDIO (>= 1024px) & NON-CLIP STATUS STATES                   */}
      {/* ===================================================================== */}
      <div
        className={`${
          selectedClip ? "hidden lg:block" : "block"
        } mx-auto max-w-7xl space-y-5 sm:space-y-6 px-3 sm:px-6 pt-5 sm:pt-6 pb-24 md:pb-16`}
      >
        {/* Top Breadcrumb & Job Status Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 sm:gap-3 min-w-0 w-full sm:w-auto">
            <Link
              href="/dashboard"
              className="clay-pill shrink-0 min-h-[44px] px-3 sm:px-3.5 py-1.5 text-xs font-semibold text-[#181715]"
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
            {selectedClip && (
              <>
                <button
                  type="button"
                  disabled={!canUndo}
                  onClick={undo}
                  title="Undo (Ctrl/Cmd+Z)"
                  className="clay-pill min-h-[44px] sm:min-h-[36px] px-3 py-1.5 text-xs font-semibold text-[#181715] disabled:opacity-40"
                >
                  <Undo2 className="h-3.5 w-3.5" />
                  <span>Undo</span>
                </button>
                <button
                  type="button"
                  disabled={!canRedo}
                  onClick={redo}
                  title="Redo (Ctrl/Cmd+Shift+Z)"
                  className="clay-pill min-h-[44px] sm:min-h-[36px] px-3 py-1.5 text-xs font-semibold text-[#181715] disabled:opacity-40"
                >
                  <Redo2 className="h-3.5 w-3.5" />
                  <span>Redo</span>
                </button>
              </>
            )}
            {job.credits_refunded && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[#168457]/12 px-3 py-1 font-mono text-xs font-semibold text-[#168457]">
                <RotateCcw className="h-3.5 w-3.5" />
                Credits Refunded
              </span>
            )}
            {processTimeText && (
              <span
                data-testid="job-total-duration-pill"
                className="inline-flex items-center gap-1 rounded-full bg-[#168457]/12 px-3 py-1 font-mono text-xs font-semibold text-[#168457]"
                title="Total processing duration from creation to completion"
              >
                <Clock className="h-3.5 w-3.5" />
                Took {processTimeText}
              </span>
            )}
            {expText && (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-3 py-1 font-mono text-xs font-medium ${
                  isExpired ? "bg-[#E54826]/15 text-[#E54826]" : "bg-[#EAE5DC] text-[#5E5A53]"
                }`}
              >
                <Clock className="h-3.5 w-3.5" />
                {expText}
              </span>
            )}
            <button
              type="button"
              onClick={() => void loadJob()}
              className="clay-pill min-h-[44px] sm:min-h-[36px] px-3 py-1.5 text-xs font-medium text-[#5E5A53] hover:text-[#181715]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
          </div>
        </div>

        {/* Engaging Animated Processing Stage Theater */}
        {isActive && <ProcessingStageTheater job={job} />}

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
              <div className="lg:col-span-5 rounded-[26px] bg-[#171614] p-6 shadow-clay border border-[#181715]/20 flex flex-col items-center space-y-4">
                {/* Top Stage Bar: Media Switcher + Person Map + Edit Text */}
                <div className="w-full flex flex-wrap items-center justify-between gap-2">
                  <div className="glass-stage-hud inline-flex flex-wrap rounded-full p-1 text-[11px] font-medium">
                    {(
                      [
                        { id: "video", label: "Video" },
                        { id: "compare", label: "Before / After" },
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

                  <div className="flex flex-wrap items-center gap-1.5">
                    {stageView === "video" && !isExpired && (
                      <>
                        <button
                          type="button"
                          onClick={() => setShowPersonMap((v) => !v)}
                          data-testid="desktop-person-map-btn"
                          className={`rounded-full px-2.5 py-1 font-mono text-[10px] font-semibold transition-colors inline-flex items-center gap-1 ${
                            showPersonMap
                              ? "bg-[#38BDF8] text-[#171614]"
                              : "bg-white/10 text-[#FCFBF8]/85 hover:bg-white/20"
                          }`}
                        >
                          <ScanFace className="h-3 w-3" />
                          Person Map
                        </button>
                        {textLayoutDraft && (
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
                      </>
                    )}
                    <span className="font-mono text-xs tabular-nums text-[#FCFBF8]/75">
                      {formatDurationMMSS(selectedClip.duration_sec)}
                    </span>
                  </div>
                </div>

                {/* Centered 9:16 Preview Frame + Integrated 44px Scrubber */}
                {isExpired ? (
                  <div className="w-full max-w-[330px] aspect-[9/16] rounded-2xl bg-[#23211E] border border-white/10 flex flex-col items-center justify-center p-6 text-center text-[#FCFBF8]/70 space-y-2">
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
                    showPersonMap={showPersonMap}
                    interactiveEditMode={interactiveEditMode}
                    textLayout={textLayoutDraft}
                    sceneLayoutMap={activeSceneLayoutMap}
                    selectedItemId={selectedCue?.id || null}
                    onSelectItem={(id, kind) => setSelectedCue({ id, kind })}
                    onUpdateCuePosition={handleUpdateCuePosition}
                    onBeginDrag={beginDragGesture}
                    onEndDrag={endDragGesture}
                    isWatermarked={isWatermarkedClip}
                    watermarkRect={watermarkRect}
                    renderState={renderState}
                    durationSecHint={selectedClip.duration_sec}
                    brandOverrides={brandOverrides}
                    isMuted={isMuted}
                    onToggleMute={() => setIsMuted((m) => !m)}
                    fallbackVideoRef={videoRef}
                  />
                ) : stageView === "compare" ? (
                  <BeforeAfterCompare
                    beforeUrl={activeCleanVideoUrl || activeVideoUrl}
                    afterUrl={activeVideoUrl}
                    beforeLabel="Raw Clean Plate"
                    afterLabel={`Final (${selectedClip.look_preset || "classic"})`}
                    accentHex={selectedClip.look_accent_color || "#F5C451"}
                  />
                ) : stageView === "thumb_text" ? (
                  <div className="relative w-full max-w-[330px] aspect-[9/16] overflow-hidden rounded-2xl bg-[#23211E] border border-white/10">
                    {activeThumbTextUrl ? (
                      <img
                        src={activeThumbTextUrl}
                        alt="9:16 Thumbnail with text overlay"
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center text-xs text-[#FCFBF8]/60">
                        Text thumbnail unavailable
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="relative w-full max-w-[330px] aspect-[9/16] overflow-hidden rounded-2xl bg-[#23211E] border border-white/10">
                    {activeThumbCleanUrl ? (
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
                )}

                {interactiveCueControls && (
                  <div className="w-full max-w-[330px] space-y-2">
                    {interactiveCueControls}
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
                      {bakingHd
                        ? "Baking HD Video…"
                        : renderState === "dirty_layout"
                          ? "Re-Bake Edits — Fast"
                          : "Bake HD MP4"}
                    </button>
                  </div>
                )}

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

                {editorialSection}
                {directorSection}
                {polishSection}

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
                        {confidenceAvailable &&
                          (() => {
                            const low = (manifestDraft.captions?.words || []).filter(
                              (w) => typeof w.confidence === "number" && w.confidence < 0.65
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
                        confidenceAvailable={confidenceAvailable}
                        onChangeManifest={(next) => updateManifest(next)}
                        onApplyAndRerender={handleSaveTranscriptAndRerender}
                        applying={savingTranscript}
                        disabled={isExpired}
                      />
                    )}
                  </div>
                )}

                {platformCopySection}

                {toast && (
                  <p className="rounded-xl bg-[#168457]/10 px-3.5 py-2 text-xs font-medium text-[#168457]">
                    {toast}
                  </p>
                )}

                {exportSection}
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
                                  (job.episode_pack?.x_thread || [])
                                    .map(
                                      (p, i) =>
                                        `${i + 1}/ ${p.replace(/^\s*\d+\s*[/.)\-:]\s*/, "")}`
                                    )
                                    .join("\n\n")
                                )
                              }
                              className="clay-pill px-2.5 py-0.5 font-mono text-[10px] text-[#181715]"
                            >
                              {copiedKey === "ep_x" ? "Copied" : "Copy"}
                            </button>
                          </div>
                          <ol className="space-y-1 text-xs text-[#5E5A53]">
                            {job.episode_pack.x_thread.map((post, idx) => {
                              const cleanedPost = post.replace(/^\s*\d+\s*[/.)\-:]\s*/, "");
                              return (
                                <li key={idx}>
                                  <span className="font-mono text-[10px] font-bold text-[#181715]">
                                    {idx + 1}/
                                  </span>{" "}
                                  {cleanedPost}
                                </li>
                              );
                            })}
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
                      onClick={() => setSelectedIndex((i) => Math.min(clips.length - 1, i + 1))}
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
                                    new Set((c.manifest?.shots || []).map((s) => s.layout))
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
    </>
  );
}
