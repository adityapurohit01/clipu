"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { emojiPngUrl } from "@/lib/api";
import {
  CaptionTemplateSpec,
  EmojiOverlaySpec,
  SceneLayoutMap,
  TextLayoutConfig,
  TextLayoutDepthBeat,
  TextLayoutForegroundCue,
  WatermarkRect,
} from "@/types/manifest";

export type InteractiveItemKind = "fg" | "depth" | "hook" | "emoji";

interface InteractiveStageOverlayProps {
  currentTime: number;
  duration?: number;
  interactiveEditMode?: boolean;
  showLayoutPreview?: boolean;
  textLayout?: TextLayoutConfig | null;
  sceneLayoutMap?: SceneLayoutMap | null;
  templates: CaptionTemplateSpec[];
  selectedItemId: string | null;
  onSelectItem?: (id: string, kind: InteractiveItemKind) => void;
  onUpdateCuePosition?: (
    id: string,
    kind: InteractiveItemKind,
    xPx: number,
    yPx: number
  ) => void;
  onBeginDrag?: () => void;
  onEndDrag?: () => void;
  showPersonZones?: boolean;
  isWatermarked?: boolean;
  watermarkRect?: WatermarkRect | null;
}

const SNAP_CENTER_X = 540;
const SNAP_THRESHOLD_PX = 16;
const DEFAULT_WATERMARK_RECT: WatermarkRect = {
  x: 48,
  y: 130,
  w: 172,
  h: 54,
  anchor: "top_left",
};

export function InteractiveStageOverlay({
  currentTime,
  duration = 0,
  interactiveEditMode = true,
  showLayoutPreview = false,
  textLayout = null,
  sceneLayoutMap,
  templates,
  selectedItemId,
  onSelectItem,
  onUpdateCuePosition,
  onBeginDrag,
  onEndDrag,
  showPersonZones = false,
  isWatermarked = false,
  watermarkRect = null,
}: InteractiveStageOverlayProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<{
    id: string;
    kind: InteractiveItemKind;
    startClientX: number;
    startClientY: number;
    origX: number;
    origY: number;
  } | null>(null);

  useEffect(() => {
    return () => {
      if (typeof document !== "undefined") {
        document.body.style.userSelect = "";
      }
    };
  }, []);
  const [snapGuides, setSnapGuides] = useState<{
    centerX: boolean;
    seamBand: boolean;
  }>({ centerX: false, seamBand: false });

  const activeSeg =
    sceneLayoutMap?.segments?.find(
      (s) => currentTime >= s.start_sec && currentTime <= s.end_sec
    ) || sceneLayoutMap?.segments?.[0] || null;

  const activeFgCues: TextLayoutForegroundCue[] = (
    textLayout?.foreground_cues || []
  ).filter(
    (c, idx) =>
      (currentTime >= c.start_sec && currentTime <= c.end_sec) ||
      (currentTime < 0.08 && idx === 0)
  );

  const activeDepthBeats: TextLayoutDepthBeat[] = (
    textLayout?.depth_beats || []
  ).filter(
    (b, idx) =>
      (currentTime >= b.start_sec && currentTime <= b.end_sec) ||
      (currentTime < 0.08 && idx === 0)
  );

  const activeEmojis: EmojiOverlaySpec[] = (
    textLayout?.emoji_overlays || []
  ).filter(
    (em, idx) =>
      (currentTime >= em.start_sec && currentTime <= em.end_sec) ||
      (currentTime < 0.08 && idx === 0)
  );

  const hookBar = textLayout?.hook_bar;
  const hookEffectiveStart = Number(hookBar?.effective_start_sec ?? 0);
  const isHookBarVisibleAtTime = Boolean(
    hookBar &&
      hookBar.enabled &&
      (hookBar.title || hookBar.kicker) &&
      ((currentTime >= hookEffectiveStart - 0.01 && currentTime <= hookEffectiveStart + 3.8) ||
        (interactiveEditMode && selectedItemId === "hook_bar"))
  );

  const progressPct =
    duration > 0 ? Math.max(1, Math.min(100, (currentTime / duration) * 100)) : 35;
  const progressBarTopPx = 108;

  const resolvedWmRect: WatermarkRect =
    watermarkRect && watermarkRect.w > 0 && watermarkRect.h > 0
      ? watermarkRect
      : textLayout?.watermark_rect &&
          textLayout.watermark_rect.w > 0 &&
          textLayout.watermark_rect.h > 0
        ? textLayout.watermark_rect
        : DEFAULT_WATERMARK_RECT;

  function startDrag(
    e: React.PointerEvent<HTMLDivElement>,
    id: string,
    kind: InteractiveItemKind,
    origX: number,
    origY: number
  ) {
    if (!interactiveEditMode) return;
    e.stopPropagation();
    e.preventDefault();
    if (typeof document !== "undefined") {
      document.body.style.userSelect = "none";
      window.getSelection()?.removeAllRanges();
    }
    onBeginDrag?.();
    onSelectItem?.(id, kind);
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      id,
      kind,
      startClientX: e.clientX,
      startClientY: e.clientY,
      origX,
      origY,
    };
  }

  function handlePointerMove(e: React.PointerEvent<HTMLDivElement>) {
    const d = dragRef.current;
    const box = containerRef.current?.getBoundingClientRect();
    if (!d || !box || box.width <= 0 || box.height <= 0 || !onUpdateCuePosition) return;

    const dxPx = ((e.clientX - d.startClientX) / box.width) * 1080;
    const dyPx = ((e.clientY - d.startClientY) / box.height) * 1920;

    let nextX = Math.max(80, Math.min(1000, Math.round(d.origX + dxPx)));
    let nextY = Math.max(180, Math.min(1680, Math.round(d.origY + dyPx)));

    let snappedCenter = false;
    if (Math.abs(nextX - SNAP_CENTER_X) <= SNAP_THRESHOLD_PX) {
      nextX = SNAP_CENTER_X;
      snappedCenter = true;
    }

    let snappedSeam = false;
    if (activeSeg?.clear_seam_band && activeSeg.clear_seam_band.length === 2) {
      const seamMid = Math.round(
        (activeSeg.clear_seam_band[0] + activeSeg.clear_seam_band[1]) / 2
      );
      if (Math.abs(nextY - seamMid) <= 22) {
        nextY = seamMid;
        snappedSeam = true;
      }
    }

    setSnapGuides({ centerX: snappedCenter, seamBand: snappedSeam });
    onUpdateCuePosition(d.id, d.kind, nextX, nextY);
  }

  function endDrag(e: React.PointerEvent<HTMLDivElement>) {
    if (typeof document !== "undefined") {
      document.body.style.userSelect = "";
    }
    if (!dragRef.current) return;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if capture was already released
    }
    dragRef.current = null;
    onEndDrag?.();
    setSnapGuides({ centerX: false, seamBand: false });
  }

  return (
    <div
      ref={containerRef}
      onPointerMove={handlePointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      className="pointer-events-none select-none absolute inset-0 overflow-hidden"
    >
      {/* Person Map: face_box, torso_box, and SPLIT clear_seam_band from scene_layout_map_json */}
      {showPersonZones && activeSeg && (
        <>
          {activeSeg.clear_seam_band && activeSeg.clear_seam_band.length === 2 && (
            <div
              data-person-map="seam-band"
              className={`absolute inset-x-0 border-y border-dashed transition-colors ${
                snapGuides.seamBand
                  ? "border-[#168457] bg-[#168457]/25"
                  : "border-[#168457]/60 bg-[#168457]/12"
              }`}
              style={{
                top: `${(activeSeg.clear_seam_band[0] / 1920) * 100}%`,
                height: `${
                  ((activeSeg.clear_seam_band[1] - activeSeg.clear_seam_band[0]) /
                    1920) *
                  100
                }%`,
              }}
            >
              <span className="absolute right-1.5 top-0.5 rounded bg-[#171614]/80 px-1 py-0.2 font-mono text-[8px] font-semibold text-[#4ADE80]">
                Clear Seam Band
              </span>
            </div>
          )}

          {(activeSeg.zones || []).map((z, idx) => (
            <div key={`${z.slot}-${idx}`}>
              {z.torso_box && z.torso_box.length === 4 && (
                <div
                  data-person-map="torso-box"
                  className="absolute rounded-md border border-dashed border-amber-300/60 bg-amber-400/12"
                  style={{
                    left: `${(z.torso_box[0] / 1080) * 100}%`,
                    top: `${(z.torso_box[1] / 1920) * 100}%`,
                    width: `${Math.max(0, ((z.torso_box[2] - z.torso_box[0]) / 1080) * 100)}%`,
                    height: `${Math.max(0, ((z.torso_box[3] - z.torso_box[1]) / 1920) * 100)}%`,
                  }}
                >
                  <span className="absolute bottom-0.5 left-1 rounded bg-[#171614]/75 px-1 font-mono text-[8px] text-amber-200">
                    {z.slot} torso
                  </span>
                </div>
              )}

              {z.face_box && z.face_box.length === 4 && (
                <div
                  data-person-map="face-box"
                  className="absolute rounded-md border border-dashed border-sky-300/75 bg-sky-400/15"
                  style={{
                    left: `${(z.face_box[0] / 1080) * 100}%`,
                    top: `${(z.face_box[1] / 1920) * 100}%`,
                    width: `${Math.max(0, ((z.face_box[2] - z.face_box[0]) / 1080) * 100)}%`,
                    height: `${Math.max(0, ((z.face_box[3] - z.face_box[1]) / 1920) * 100)}%`,
                  }}
                >
                  <span className="absolute -top-3.5 left-0 rounded bg-[#171614]/80 px-1 font-mono text-[8px] text-sky-200">
                    {z.slot} face
                  </span>
                </div>
              )}
            </div>
          ))}
        </>
      )}

      {/* Free-Tier Proportional Watermark Preview (matches FFmpeg overlay 1:1) */}
      {isWatermarked && (
        <div
          data-testid="free-watermark-preview"
          className="absolute flex flex-col items-start gap-1"
          style={{
            left: `${(resolvedWmRect.x / 1080) * 100}%`,
            top: `${(resolvedWmRect.y / 1920) * 100}%`,
            width: `${Math.max(12, (resolvedWmRect.w / 1080) * 100)}%`,
          }}
        >
          <img
            src="/clipu-watermark.png"
            alt="Clipu free watermark"
            draggable={false}
            className="pointer-events-none w-full h-auto opacity-95 drop-shadow"
          />
          <Link
            href="/billing"
            className="pointer-events-auto whitespace-nowrap rounded-full bg-[#171614]/85 px-2 py-0.5 font-mono text-[9px] font-semibold text-[#FEF08A] border border-white/15 hover:bg-[#171614] hover:text-white"
          >
            Remove watermark — from ₹99
          </Link>
        </div>
      )}

      {/* Magnetic center snap line */}
      {interactiveEditMode && snapGuides.centerX && (
        <div
          className="absolute inset-y-0 w-px bg-[#E54826]"
          style={{ left: "50%" }}
        />
      )}

      {/* Draggable Persistent Hook Title Bar (respects hook_bar.effective_start_sec) */}
      {(interactiveEditMode || showLayoutPreview) && textLayout && isHookBarVisibleAtTime && hookBar && (
        <div
          onPointerDown={
            interactiveEditMode
              ? (e) => startDrag(e, "hook_bar", "hook", hookBar.x_px, hookBar.y_px)
              : undefined
          }
          style={{
            left: `${(hookBar.x_px / 1080) * 100}%`,
            top: `${(hookBar.y_px / 1920) * 100}%`,
            transform: `translate(-50%, -50%) scale(${hookBar.scale || 1}) rotate(${hookBar.rotation_deg || 0}deg)`,
          }}
          className={`${interactiveEditMode ? "pointer-events-auto cursor-grab active:cursor-grabbing" : "pointer-events-none"} touch-none absolute w-max max-w-[86%] select-none rounded-xl px-3 py-1.5 text-center shadow-lg transition-shadow ${
            hookBar.style === "vermilion_pill"
              ? "bg-[#E54826] text-[#FCFBF8]"
              : hookBar.style === "minimal_paper"
                ? "bg-[#FCFBF8] text-[#181715]"
                : "bg-[#171614]/90 text-white"
          } ${
            selectedItemId === "hook_bar"
              ? "ring-2 ring-[#E54826] ring-offset-1 ring-offset-transparent"
              : "hover:ring-1 hover:ring-white/60"
          }`}
        >
          {hookBar.kicker && (
            <div
              className={`font-mono text-[8px] font-bold uppercase tracking-wider ${
                hookBar.style === "vermilion_pill" ? "text-[#FFE600]" : "text-[#E54826]"
              }`}
            >
              {hookBar.kicker}
            </div>
          )}
          {hookBar.title && (
            <div className="text-[11px] font-extrabold leading-tight">{hookBar.title}</div>
          )}
        </div>
      )}

      {/* 6px Animated Progress Bar Preview (y=108) */}
      {(interactiveEditMode || showLayoutPreview) && textLayout && textLayout.progress_bar_enabled !== false && (
        <div
          className="pointer-events-none absolute overflow-hidden rounded-full bg-white/25"
          style={{
            left: `${(120 / 1080) * 100}%`,
            width: `${(768 / 1080) * 100}%`,
            top: `${(progressBarTopPx / 1920) * 100}%`,
            height: "3px",
          }}
        >
          <div
            className="h-full bg-[#E54826] transition-[width] duration-100"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      )}

      {/* Draggable Noto Color Emoji PNG Overlays */}
      {(interactiveEditMode || showLayoutPreview) &&
        textLayout &&
        activeEmojis.map((em) => {
          const selected = interactiveEditMode && selectedItemId === em.id;
          const sizePctW = (em.size_px / 1080) * 100;
          return (
            <div
              key={em.id}
              onPointerDown={
                interactiveEditMode ? (e) => startDrag(e, em.id, "emoji", em.x_px, em.y_px) : undefined
              }
              style={{
                left: `${(em.x_px / 1080) * 100}%`,
                top: `${(em.y_px / 1920) * 100}%`,
                width: `${Math.max(7, sizePctW)}%`,
                transform: "translate(-50%, -50%)",
              }}
              className={`${interactiveEditMode ? "pointer-events-auto cursor-grab active:cursor-grabbing" : "pointer-events-none"} touch-none absolute aspect-square select-none rounded-lg p-0.5 ${
                selected ? "ring-2 ring-[#E54826] bg-black/25" : "hover:ring-1 hover:ring-white/50"
              }`}
              title={`Emoji :${em.shortcode}: (${em.start_sec.toFixed(1)}s–${em.end_sec.toFixed(1)}s)`}
            >
              <img
                src={emojiPngUrl(em.shortcode)}
                alt={em.shortcode}
                draggable={false}
                className="h-full w-full object-contain pointer-events-none"
              />
            </div>
          );
        })}

      {/* Depth hero beat drag handles */}
      {interactiveEditMode &&
        textLayout &&
        activeDepthBeats.map((b) => {
          const selected = selectedItemId === b.id;
          return (
            <div
              key={b.id}
              onPointerDown={(e) => startDrag(e, b.id, "depth", b.x_px, b.y_px)}
              style={{
                left: `${(b.x_px / 1080) * 100}%`,
                top: `${(b.y_px / 1920) * 100}%`,
                transform: `translate(-50%, -50%) scale(${b.scale || 1}) rotate(${b.rotation_deg || 0}deg)`,
              }}
              className={`pointer-events-auto touch-none absolute cursor-grab active:cursor-grabbing select-none rounded-lg px-2 py-1 transition-shadow ${
                selected
                  ? "border-2 border-[#FEF08A] bg-[#171614]/35 shadow-lg"
                  : "border border-dashed border-[#FEF08A]/55 bg-transparent hover:border-[#FEF08A]"
              }`}
            >
              <span className="block whitespace-pre text-center font-mono text-[9px] font-bold uppercase text-[#FEF08A]">
                Depth: {b.lines.join(" / ")}
              </span>
            </div>
          );
        })}

      {/* Foreground caption interactive draggable cues */}
      {(interactiveEditMode || showLayoutPreview) &&
        textLayout &&
        activeFgCues.map((cue) => {
          const selected = interactiveEditMode && selectedItemId === cue.id;
          const tpl = templates.find((t) => t.template_id === cue.template_id);
          const primaryHex = tpl?.colors?.primary_hex || "#FFFFFF";
          const activeHex = tpl?.colors?.active_hex || "#FFE600";
          const hasPill = Boolean(tpl?.style?.has_pill_layer);
          const pillBg = tpl?.colors?.pill_bg_hex || "#171614";
          const isUpper = tpl?.case_transform === "upper";
          const isLower = tpl?.case_transform === "lower";
          const fontSizePx = Math.max(12, Math.min(24, ((tpl?.latin?.font_size || 78) / 1080) * 320));

          return (
            <div
              key={cue.id}
              onPointerDown={
                interactiveEditMode ? (e) => startDrag(e, cue.id, "fg", cue.x_px, cue.y_px) : undefined
              }
              style={{
                left: `${(cue.x_px / 1080) * 100}%`,
                top: `${(cue.y_px / 1920) * 100}%`,
                transform: `translate(-50%, -50%) scale(${cue.scale || 1}) rotate(${cue.rotation_deg || 0}deg)`,
              }}
              className={`${interactiveEditMode ? "pointer-events-auto cursor-grab active:cursor-grabbing" : "pointer-events-none"} touch-none absolute w-max max-w-[86%] select-none rounded-xl px-2.5 py-1 text-center ${
                selected
                  ? "z-[6] ring-2 ring-[#E54826] ring-offset-1 ring-offset-transparent"
                  : "hover:ring-1 hover:ring-white/50"
              }`}
            >
              <div
                className="rounded-lg px-2 py-0.5 font-extrabold leading-tight"
                style={{
                  backgroundColor: hasPill ? `${pillBg}CC` : "transparent",
                  fontSize: `${fontSizePx}px`,
                  textShadow: hasPill
                    ? "none"
                    : "0 1.5px 0 #000, -1px -1px 0 #000, 1px -1px 0 #000",
                }}
              >
                {cue.lines.map((ln, lIdx) => {
                  const displayLn = isUpper
                    ? ln.toUpperCase()
                    : isLower
                      ? ln.toLowerCase()
                      : ln;
                  return (
                    <div
                      key={lIdx}
                      style={{ color: lIdx === cue.lines.length - 1 ? activeHex : primaryHex }}
                    >
                      {displayLn}
                    </div>
                  );
                })}
              </div>
              {selected && (
                <span className="mt-0.5 inline-block rounded-full bg-[#E54826] px-1.5 py-0.2 font-mono text-[8px] font-bold text-white">
                  {cue.x_px},{cue.y_px}
                </span>
              )}
            </div>
          );
        })}
    </div>
  );
}
