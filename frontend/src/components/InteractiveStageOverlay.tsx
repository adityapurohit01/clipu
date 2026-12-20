"use client";

import { useRef, useState } from "react";
import { emojiPngUrl } from "@/lib/api";
import {
  CaptionTemplateSpec,
  EmojiOverlaySpec,
  SceneLayoutMap,
  TextLayoutConfig,
  TextLayoutDepthBeat,
  TextLayoutForegroundCue,
} from "@/types/manifest";

export type InteractiveItemKind = "fg" | "depth" | "hook" | "emoji";

interface InteractiveStageOverlayProps {
  currentTime: number;
  duration?: number;
  textLayout: TextLayoutConfig;
  sceneLayoutMap?: SceneLayoutMap | null;
  templates: CaptionTemplateSpec[];
  selectedItemId: string | null;
  onSelectItem: (id: string, kind: InteractiveItemKind) => void;
  onUpdateCuePosition: (
    id: string,
    kind: InteractiveItemKind,
    xPx: number,
    yPx: number
  ) => void;
  showPersonZones?: boolean;
}

const SNAP_CENTER_X = 540;
const SNAP_THRESHOLD_PX = 16;

export function InteractiveStageOverlay({
  currentTime,
  duration = 0,
  textLayout,
  sceneLayoutMap,
  templates,
  selectedItemId,
  onSelectItem,
  onUpdateCuePosition,
  showPersonZones = true,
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
  const [snapGuides, setSnapGuides] = useState<{
    centerX: boolean;
    seamBand: boolean;
  }>({ centerX: false, seamBand: false });

  const activeSeg =
    sceneLayoutMap?.segments?.find(
      (s) => currentTime >= s.start_sec && currentTime <= s.end_sec
    ) || sceneLayoutMap?.segments?.[0] || null;

  const activeFgCues: TextLayoutForegroundCue[] = (
    textLayout.foreground_cues || []
  ).filter(
    (c, idx) =>
      (currentTime >= c.start_sec && currentTime <= c.end_sec) ||
      (currentTime < 0.08 && idx === 0)
  );

  const activeDepthBeats: TextLayoutDepthBeat[] = (
    textLayout.depth_beats || []
  ).filter(
    (b, idx) =>
      (currentTime >= b.start_sec && currentTime <= b.end_sec) ||
      (currentTime < 0.08 && idx === 0)
  );

  const activeEmojis: EmojiOverlaySpec[] = (
    textLayout.emoji_overlays || []
  ).filter(
    (em, idx) =>
      (currentTime >= em.start_sec && currentTime <= em.end_sec) ||
      (currentTime < 0.08 && idx === 0)
  );

  const hookBar = textLayout.hook_bar;
  const progressPct =
    duration > 0 ? Math.max(1, Math.min(100, (currentTime / duration) * 100)) : 35;

  function startDrag(
    e: React.PointerEvent<HTMLDivElement>,
    id: string,
    kind: InteractiveItemKind,
    origX: number,
    origY: number
  ) {
    e.stopPropagation();
    e.preventDefault();
    onSelectItem(id, kind);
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
    if (!d || !box || box.width <= 0 || box.height <= 0) return;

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
    if (!dragRef.current) return;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if capture was already released
    }
    dragRef.current = null;
    setSnapGuides({ centerX: false, seamBand: false });
  }

  return (
    <div
      ref={containerRef}
      onPointerMove={handlePointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      className="pointer-events-none absolute inset-0 overflow-hidden"
    >
      {/* Person face avoidance outlines & Split clear seam band */}
      {showPersonZones && activeSeg && (
        <>
          {activeSeg.clear_seam_band && activeSeg.clear_seam_band.length === 2 && (
            <div
              className={`absolute inset-x-0 border-y border-dashed transition-colors ${
                snapGuides.seamBand
                  ? "border-[#168457] bg-[#168457]/20"
                  : "border-[#168457]/45 bg-[#168457]/5"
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
              <span className="absolute right-1.5 top-0.5 font-mono text-[8px] font-semibold text-[#168457]">
                Split Seam Band
              </span>
            </div>
          )}

          {(activeSeg.zones || []).map((z, idx) => (
            <div
              key={`${z.slot}-${idx}`}
              className="absolute rounded-md border border-dashed border-sky-300/45 bg-sky-400/5"
              style={{
                left: `${(z.face_box[0] / 1080) * 100}%`,
                top: `${(z.face_box[1] / 1920) * 100}%`,
                width: `${((z.face_box[2] - z.face_box[0]) / 1080) * 100}%`,
                height: `${((z.face_box[3] - z.face_box[1]) / 1920) * 100}%`,
              }}
            >
              <span className="absolute -top-3.5 left-0 font-mono text-[8px] text-sky-200/80">
                {z.slot} face
              </span>
            </div>
          ))}
        </>
      )}

      {/* Magnetic center snap line */}
      {snapGuides.centerX && (
        <div
          className="absolute inset-y-0 w-px bg-[#E54826]"
          style={{ left: "50%" }}
        />
      )}

      {/* Draggable Persistent Top Hook Title Bar */}
      {hookBar && hookBar.enabled && (hookBar.title || hookBar.kicker) && (
        <div
          onPointerDown={(e) => startDrag(e, "hook_bar", "hook", hookBar.x_px, hookBar.y_px)}
          style={{
            left: `${(hookBar.x_px / 1080) * 100}%`,
            top: `${(hookBar.y_px / 1920) * 100}%`,
            transform: `translate(-50%, -50%) scale(${hookBar.scale || 1}) rotate(${hookBar.rotation_deg || 0}deg)`,
          }}
          className={`pointer-events-auto touch-none absolute max-w-[82%] cursor-grab active:cursor-grabbing select-none rounded-xl px-3 py-1.5 text-center shadow-lg transition-shadow ${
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

      {/* 6px Animated Progress Bar Preview (y=1270, x=120..888) */}
      {textLayout.progress_bar_enabled !== false && (
        <div
          className="pointer-events-none absolute overflow-hidden rounded-full bg-white/25"
          style={{
            left: `${(120 / 1080) * 100}%`,
            width: `${(768 / 1080) * 100}%`,
            top: `${(1270 / 1920) * 100}%`,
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
      {activeEmojis.map((em) => {
        const selected = selectedItemId === em.id;
        const sizePctW = (em.size_px / 1080) * 100;
        return (
          <div
            key={em.id}
            onPointerDown={(e) => startDrag(e, em.id, "emoji", em.x_px, em.y_px)}
            style={{
              left: `${(em.x_px / 1080) * 100}%`,
              top: `${(em.y_px / 1920) * 100}%`,
              width: `${Math.max(7, sizePctW)}%`,
              transform: "translate(-50%, -50%)",
            }}
            className={`pointer-events-auto touch-none absolute aspect-square cursor-grab active:cursor-grabbing select-none rounded-lg p-0.5 ${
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

      {/* Depth hero beat drag handles (interactive bounding handle while WebGL2 composites behind speaker) */}
      {activeDepthBeats.map((b) => {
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
      {activeFgCues.map((cue) => {
        const selected = selectedItemId === cue.id;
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
            onPointerDown={(e) => startDrag(e, cue.id, "fg", cue.x_px, cue.y_px)}
            style={{
              left: `${(cue.x_px / 1080) * 100}%`,
              top: `${(cue.y_px / 1920) * 100}%`,
              transform: `translate(-50%, -50%) scale(${cue.scale || 1}) rotate(${cue.rotation_deg || 0}deg)`,
            }}
            className={`pointer-events-auto touch-none absolute max-w-[82%] cursor-grab active:cursor-grabbing select-none rounded-xl px-2.5 py-1 text-center ${
              selected
                ? "ring-2 ring-[#E54826] ring-offset-1 ring-offset-transparent"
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
