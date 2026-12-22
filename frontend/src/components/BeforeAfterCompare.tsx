"use client";

import { useEffect, useRef, useState } from "react";
import { Volume2, VolumeX } from "lucide-react";
import { HERO_MASCOT_SRC } from "@/lib/mascots";

interface BeforeAfterCompareProps {
  beforeUrl?: string | null;
  afterUrl?: string | null;
  beforeLabel?: string;
  afterLabel?: string;
  accentHex?: string;
  aspectClass?: string;
}

export function BeforeAfterCompare({
  beforeUrl,
  afterUrl,
  beforeLabel = "Before · Raw Clip",
  afterLabel = "After · Aurora Look",
  accentHex = "#F5C451",
  aspectClass = "aspect-[9/16]",
}: BeforeAfterCompareProps) {
  const [splitPct, setSplitPct] = useState(52);
  const [isPlaying, setIsPlaying] = useState(true);
  const [muted, setMuted] = useState(true);
  const beforeRef = useRef<HTMLVideoElement | null>(null);
  const afterRef = useRef<HTMLVideoElement | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const bv = beforeRef.current;
    const av = afterRef.current;
    if (!bv || !av) return;
    const syncTimer = window.setInterval(() => {
      if (Math.abs(bv.currentTime - av.currentTime) > 0.14) {
        try {
          bv.currentTime = av.currentTime;
        } catch {
          // ignore seek race
        }
      }
    }, 450);
    return () => window.clearInterval(syncTimer);
  }, [beforeUrl, afterUrl]);

  function togglePlay() {
    const next = !isPlaying;
    setIsPlaying(next);
    [beforeRef.current, afterRef.current].forEach((vid) => {
      if (!vid) return;
      if (next) void vid.play().catch(() => {});
      else vid.pause();
    });
  }

  function updateFromClientX(clientX: number) {
    const el = boxRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const raw = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setSplitPct(Math.max(8, Math.min(92, Math.round(raw))));
  }

  const hasVideos = Boolean(beforeUrl && afterUrl);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-full bg-[#EAE5DC] p-1 text-[11px] font-semibold">
          <button
            type="button"
            onClick={() => setSplitPct(88)}
            className={`min-h-[34px] rounded-full px-3 py-1 transition-colors ${
              splitPct > 70 ? "bg-[#181715] text-[#FCFBF8]" : "text-[#5E5A53] hover:text-[#181715]"
            }`}
          >
            {beforeLabel}
          </button>
          <button
            type="button"
            onClick={() => setSplitPct(50)}
            className={`min-h-[34px] rounded-full px-3 py-1 transition-colors ${
              splitPct >= 30 && splitPct <= 70 ? "bg-[#FCFBF8] text-[#181715] shadow-clay-sm" : "text-[#5E5A53]"
            }`}
          >
            50 / 50 Wipe
          </button>
          <button
            type="button"
            onClick={() => setSplitPct(12)}
            className={`min-h-[34px] rounded-full px-3 py-1 transition-colors ${
              splitPct < 30 ? "bg-[#E54826] text-[#FCFBF8]" : "text-[#5E5A53] hover:text-[#181715]"
            }`}
          >
            {afterLabel}
          </button>
        </div>

        {hasVideos && (
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={togglePlay}
              className="min-h-[34px] rounded-full border border-[#181715]/15 bg-[#FCFBF8] px-3 py-1 font-mono text-[10px] font-bold text-[#181715]"
            >
              {isPlaying ? "Pause Sync" : "Play Sync"}
            </button>
            <button
              type="button"
              onClick={() => setMuted((m) => !m)}
              aria-label={muted ? "Unmute After reel" : "Mute After reel"}
              className="min-h-[34px] min-w-[34px] flex items-center justify-center rounded-full border border-[#181715]/15 bg-[#FCFBF8] text-[#181715]"
            >
              {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
            </button>
          </div>
        )}
      </div>

      <div
        ref={boxRef}
        onPointerDown={(e) => updateFromClientX(e.clientX)}
        onPointerMove={(e) => {
          if (e.buttons === 1) updateFromClientX(e.clientX);
        }}
        className={`relative mx-auto w-full max-w-[330px] ${aspectClass} select-none overflow-hidden rounded-2xl border border-white/15 bg-[#12100E] shadow-2xl cursor-ew-resize touch-none`}
      >
        {/* Base Layer: AFTER (Art-directed finished reel) */}
        {hasVideos ? (
          <video
            ref={afterRef}
            src={afterUrl || undefined}
            autoPlay
            loop
            playsInline
            muted={muted}
            className="absolute inset-0 h-full w-full object-cover"
          />
        ) : (
          <div
            className="absolute inset-0 flex flex-col justify-between p-4"
            style={{
              background:
                "radial-gradient(circle at 50% 34%, rgba(245, 196, 81, 0.34), rgba(20, 14, 8, 0.96) 68%)",
            }}
          >
            <div className="flex items-center justify-between text-[9px] font-mono text-[#FFF8E7]/75">
              <span>AURORA • 9:16</span>
              <span className="rounded-full bg-[#F5C451]/20 px-2 py-0.5 text-[#F5C451]">-14 LUFS</span>
            </div>
            <div className="relative my-auto flex flex-col items-center">
              <span
                className="font-display text-4xl font-black tracking-tight opacity-90"
                style={{ color: accentHex }}
              >
                IMPACT
              </span>
              <div className="-mt-3 h-24 w-20 rounded-t-full bg-gradient-to-b from-[#3A3128] to-[#1D1813] border border-[#F5C451]/40 shadow-[0_0_28px_rgba(245,196,81,0.35)]" />
              <div className="mt-3 w-full rounded-xl bg-[#18120B]/90 border border-[#F5C451]/35 px-3 py-2 text-center">
                <p className="text-[11px] font-bold text-[#FFF8E7]">
                  Very <span className="italic font-serif text-[#F5C451]">hard</span> to ignore
                </p>
              </div>
            </div>
            <div className="mx-auto rounded-full bg-[#18120B]/90 px-4 py-1.5 text-xs font-bold text-[#FFF8E7]">
              Watch the <span style={{ color: accentHex }}>shift</span> happen
            </div>
          </div>
        )}

        {/* Top Clipped Layer: BEFORE (Raw footage) */}
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
        >
          {hasVideos ? (
            <video
              ref={beforeRef}
              src={beforeUrl || undefined}
              autoPlay
              loop
              playsInline
              muted
              className="h-full w-full object-cover"
            />
          ) : (
            <div className="flex h-full w-full flex-col justify-between bg-[#2B2926] p-4">
              <div className="flex items-center justify-between text-[9px] font-mono text-white/60">
                <span>RAW INPUT</span>
                <span>UNCUT</span>
              </div>
              <div className="my-auto flex flex-col items-center opacity-75">
                <div className="h-14 w-14 rounded-full bg-[#524E48]" />
                <div className="mt-1 h-20 w-24 rounded-t-3xl bg-[#433F3A]" />
                <p className="mt-3 font-mono text-[10px] text-white/55">No depth • No pacing • Flat room</p>
              </div>
              <div className="h-6" />
            </div>
          )}
        </div>

        {/* Corner Labels */}
        <span className="pointer-events-none absolute left-2.5 top-2.5 rounded-full bg-black/65 px-2.5 py-0.5 font-mono text-[9px] font-bold uppercase text-white backdrop-blur-sm">
          Before
        </span>
        <span className="pointer-events-none absolute right-2.5 top-2.5 rounded-full bg-[#F5C451] px-2.5 py-0.5 font-mono text-[9px] font-bold uppercase text-[#14110B] shadow">
          After
        </span>

        {/* Divider Line + Mascot Wipe Handle */}
        <div
          className="pointer-events-none absolute inset-y-0 z-10 w-0.5 bg-white/90 shadow-[0_0_12px_rgba(0,0,0,0.65)]"
          style={{ left: `${splitPct}%` }}
        >
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 flex h-11 w-11 items-center justify-center rounded-full border-2 border-white bg-[#FCFBF8] shadow-lg">
            <img
              src={HERO_MASCOT_SRC}
              alt="Drag to compare Before and After"
              className="h-8 w-8 object-contain"
            />
          </div>
        </div>
      </div>

      <input
        type="range"
        min={8}
        max={92}
        value={splitPct}
        onChange={(e) => setSplitPct(Number(e.target.value))}
        aria-label="Before and After wipe position"
        className="mx-auto block w-full max-w-[330px] accent-[#E54826]"
      />
    </div>
  );
}
