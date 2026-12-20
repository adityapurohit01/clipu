"use client";

import { useEffect, useState } from "react";
import {
  AudioLines,
  BrainCircuit,
  CheckCircle2,
  Clapperboard,
  DownloadCloud,
  Film,
  ScanFace,
  SlidersHorizontal,
  Timer,
} from "lucide-react";
import { JobRecord } from "@/types/manifest";
import { formatElapsedClock, parseUtcMs } from "@/lib/time";

interface PipelineStepDef {
  key: string;
  title: string;
  subtitle: string;
  etaHint: string;
  icon: typeof DownloadCloud;
}

const STUDIO_STEPS: PipelineStepDef[] = [
  {
    key: "ingesting",
    title: "Ingest & 16 kHz Audio",
    subtitle: "Downloading source media & isolating crisp 16 kHz mono waveform",
    etaHint: "Stage 1",
    icon: DownloadCloud,
  },
  {
    key: "transcribing",
    title: "Word-Level Transcription",
    subtitle: "Generating word timestamps, multi-language speech & energy peaks",
    etaHint: "Stage 2",
    icon: AudioLines,
  },
  {
    key: "finding_hooks",
    title: "Viral Story-Arc Brain",
    subtitle: "Finding complete setups, punchlines, crowd reactions & scroll hooks",
    etaHint: "Stage 3",
    icon: BrainCircuit,
  },
  {
    key: "analyzing_layouts",
    title: "Speaker & Layout Vision",
    subtitle: "Tracking active speakers, 50/50 split panes & 2026 safe zones",
    etaHint: "Stage 4–6",
    icon: ScanFace,
  },
  {
    key: "rendering",
    title: "Depth Matting & HD Master",
    subtitle: "Compositing behind-head depth, karaoke captions & -14 LUFS loudness",
    etaHint: "Stage 7",
    icon: Clapperboard,
  },
];

function resolveActiveStepIndex(stage?: string, status?: string, progress?: number): number {
  const st = (status || "").toLowerCase();
  if (st === "completed") return STUDIO_STEPS.length;
  const s = (stage || "").toLowerCase();
  if (s.includes("ingest") || s.includes("queue")) return 0;
  if (s.includes("transcrib")) return 1;
  if (s.includes("highlight") || s.includes("hook") || s.includes("arc") || s.includes("slic")) {
    return 2;
  }
  if (
    s.includes("analyz") ||
    s.includes("layout") ||
    s.includes("track") ||
    s.includes("shot") ||
    s.includes("align") ||
    s.includes("smooth")
  ) {
    return 3;
  }
  if (s.includes("render") || s.includes("packag") || s.includes("caption")) return 4;
  const pct = Number(progress || 0);
  if (pct >= 68) return 4;
  if (pct >= 48) return 3;
  if (pct >= 38) return 2;
  if (pct >= 20) return 1;
  return 0;
}

const STUDIO_TIPS = [
  "Clip-first architecture inspects vision only on winning segments — never wasting compute on cut footage.",
  "Captions automatically adjust height around detected faces and stay inside TikTok & Reels 2026 safe zones.",
  "Silero VAD trims dead pauses while preserving acoustic reaction & laughter tails cleanly.",
  "Once finished, drag captions, toggle Person Map, and fine-tune words with instant Fast Re-Bake.",
];

export function ProcessingStageTheater({ job }: { job: JobRecord }) {
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [tipIdx, setTipIdx] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    const id = window.setInterval(() => setTipIdx((prev) => (prev + 1) % STUDIO_TIPS.length), 6500);
    return () => window.clearInterval(id);
  }, []);

  const startMs = parseUtcMs(job.created_at) ?? nowMs;
  const elapsedSec = Math.max(0, Math.floor((nowMs - startMs) / 1000));
  const pct = Math.min(99, Math.max(3, Math.round(job.progress || 0)));
  const activeIdx = resolveActiveStepIndex(job.stage, job.status, pct);
  const clipSlots = Math.max(1, Math.min(4, Number(job.target_clips || 3)));

  return (
    <div className="clay-card overflow-hidden p-4 sm:p-6 space-y-5">
      {/* Top Studio Telemetry Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#181715]/10 pb-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="relative flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-[#E54826]/12 border border-[#E54826]/25">
            <span className="absolute inline-flex h-7 w-7 animate-ping rounded-full bg-[#E54826]/30" />
            <Clapperboard className="relative h-5 w-5 text-[#E54826]" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E54826] px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider text-[#FCFBF8]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#FCFBF8] animate-pulse" />
                Step {Math.min(STUDIO_STEPS.length, activeIdx + 1)} of {STUDIO_STEPS.length}
              </span>
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wide text-[#5E5A53]">
                {job.stage || "preparing"}
              </span>
            </div>
            <p className="mt-1 font-display text-base sm:text-lg font-bold text-[#181715] truncate">
              {job.message || STUDIO_STEPS[Math.min(activeIdx, STUDIO_STEPS.length - 1)].title}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="clay-well flex items-center gap-2 rounded-2xl px-3.5 py-2">
            <Timer className="h-4 w-4 text-[#E54826]" />
            <div>
              <p className="font-mono text-[9px] uppercase tracking-wider text-[#5E5A53]">
                Elapsed
              </p>
              <p className="font-mono text-sm font-bold tabular-nums text-[#181715]">
                {formatElapsedClock(elapsedSec)}
              </p>
            </div>
          </div>

          <div className="clay-well flex items-center gap-2 rounded-2xl px-3.5 py-2">
            <div>
              <p className="font-mono text-[9px] uppercase tracking-wider text-[#5E5A53]">
                Progress
              </p>
              <p className="font-mono text-sm font-bold tabular-nums text-[#E54826]">{pct}%</p>
            </div>
          </div>
        </div>
      </div>

      {/* Smooth Animated Progress Bar */}
      <div className="space-y-1.5">
        <div className="relative h-2.5 overflow-hidden rounded-full bg-[#EAE5DC]">
          <div
            className="h-full rounded-full bg-gradient-to-r from-[#E54826] via-[#F26B46] to-[#E54826] transition-all duration-500"
            style={{ width: `${pct}%` }}
          />
          <div
            className="pointer-events-none absolute inset-y-0 w-24 animate-pulse bg-gradient-to-r from-transparent via-white/40 to-transparent"
            style={{ left: `calc(${Math.max(0, pct - 12)}%)` }}
          />
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-[#5E5A53]">
          <span>
            {job.stt_mode ? `STT: ${job.stt_mode}` : "Auto STT"} •{" "}
            {job.caption_script === "hinglish" ? "Romanized Hinglish" : "Original Script"} •{" "}
            {job.enable_jumpcuts ? "Jump-Cuts ON" : "Standard Pacing"}
          </span>
          <span>Auto-polling live updates every 2s</span>
        </div>
      </div>

      {/* Two-Column Interactive Pipeline Steps + Live 9:16 Studio Deck Preview */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* 5 Animated Stages */}
        <div className="space-y-2.5 lg:col-span-7">
          {STUDIO_STEPS.map((step, idx) => {
            const Icon = step.icon;
            const isDone = idx < activeIdx;
            const isCurr = idx === activeIdx;
            return (
              <div
                key={step.key}
                className={`relative flex items-center justify-between gap-3 rounded-2xl border p-3.5 transition-all duration-300 ${
                  isCurr
                    ? "border-[#E54826]/45 bg-[#FCFBF8] shadow-clay-sm"
                    : isDone
                    ? "border-[#168457]/25 bg-[#168457]/[0.05]"
                    : "border-[#181715]/8 bg-[#F5F2EB]/60 opacity-65"
                }`}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div
                    className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl transition-colors ${
                      isDone
                        ? "bg-[#168457] text-[#FCFBF8]"
                        : isCurr
                        ? "bg-[#E54826] text-[#FCFBF8]"
                        : "bg-[#EAE5DC] text-[#5E5A53]"
                    }`}
                  >
                    {isDone ? (
                      <CheckCircle2 className="h-5 w-5" />
                    ) : (
                      <Icon className={`h-4 w-4 ${isCurr ? "animate-pulse" : ""}`} />
                    )}
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <p className="text-xs sm:text-sm font-bold text-[#181715] truncate">
                        {step.title}
                      </p>
                      <span className="hidden sm:inline font-mono text-[10px] text-[#5E5A53]">
                        {step.etaHint}
                      </span>
                    </div>
                    <p className="text-[11px] text-[#5E5A53] line-clamp-1">
                      {isCurr && job.message ? job.message : step.subtitle}
                    </p>
                  </div>
                </div>

                {/* Live animated equalizer / completion pill */}
                {isCurr ? (
                  <div
                    className="flex h-6 shrink-0 items-end gap-0.5 px-1.5"
                    aria-label="Processing active"
                  >
                    <span className="w-1 h-2.5 rounded-full bg-[#E54826] animate-bounce" />
                    <span
                      className="w-1 h-4 rounded-full bg-[#E54826] animate-bounce"
                      style={{ animationDelay: "120ms" }}
                    />
                    <span
                      className="w-1 h-3 rounded-full bg-[#E54826] animate-bounce"
                      style={{ animationDelay: "240ms" }}
                    />
                    <span
                      className="w-1 h-5 rounded-full bg-[#E54826] animate-bounce"
                      style={{ animationDelay: "360ms" }}
                    />
                  </div>
                ) : isDone ? (
                  <span className="shrink-0 rounded-full bg-[#168457]/12 px-2.5 py-0.5 font-mono text-[10px] font-bold text-[#168457]">
                    DONE
                  </span>
                ) : (
                  <span className="shrink-0 font-mono text-[10px] text-[#5E5A53]">QUEUED</span>
                )}
              </div>
            );
          })}
        </div>

        {/* Right Side: Live 9:16 Studio Clip Deck Wireframes + Rotating Studio Note */}
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-[#181715]/10 bg-[#F5F2EB]/70 p-4 lg:col-span-5">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-bold uppercase tracking-wider text-[#181715]">
                <Film className="h-3.5 w-3.5 text-[#E54826]" />
                Assembling {job.target_clips || clipSlots} Vertical{" "}
                {(job.target_clips || clipSlots) === 1 ? "Short" : "Shorts"}
              </span>
              <span className="font-mono text-[10px] text-[#5E5A53]">1080×1920</span>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              {Array.from({ length: Math.min(3, clipSlots) }).map((_, i) => (
                <div
                  key={i}
                  className="relative aspect-[9/16] overflow-hidden rounded-2xl border border-[#181715]/15 bg-[#171614] p-2 flex flex-col justify-between"
                >
                  <div
                    className="absolute inset-0 animate-pulse bg-gradient-to-b from-white/[0.06] via-transparent to-black/40"
                    style={{ animationDelay: `${i * 220}ms` }}
                  />
                  <div className="relative flex items-center justify-between">
                    <span className="rounded-md bg-white/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[#FCFBF8]/80">
                      #{i + 1}
                    </span>
                    <span className="h-1.5 w-6 rounded-full bg-[#E54826]/70 animate-pulse" />
                  </div>

                  {/* Silhouette / speaker placeholder */}
                  <div className="relative mx-auto my-auto flex flex-col items-center gap-1 opacity-35">
                    <div className="h-6 w-6 rounded-full bg-[#FCFBF8]/40" />
                    <div className="h-7 w-10 rounded-t-xl bg-[#FCFBF8]/30" />
                  </div>

                  {/* Kinetic caption shimmer */}
                  <div className="relative space-y-1 pb-2">
                    <div className="mx-auto h-2 w-12 rounded-full bg-[#FFE600]/65 animate-pulse" />
                    <div className="mx-auto h-2 w-16 rounded-full bg-white/30" />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-[#181715]/10 bg-[#FCFBF8] p-3">
            <p className="flex items-center gap-1.5 font-mono text-[10px] font-bold uppercase tracking-wider text-[#E54826]">
              <SlidersHorizontal className="h-3 w-3" />
              Studio Engine Note
            </p>
            <p className="mt-1 text-xs leading-relaxed text-[#5E5A53]">{STUDIO_TIPS[tipIdx]}</p>
          </div>
        </div>
      </div>
    </div>
  );
}
