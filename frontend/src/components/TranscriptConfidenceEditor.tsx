"use client";

import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Loader2,
  RefreshCw,
  RotateCcw,
  Scissors,
} from "lucide-react";
import { ClipManifest, WordItem } from "@/types/manifest";

interface TranscriptConfidenceEditorProps {
  manifest: ClipManifest;
  originalWords?: WordItem[];
  confidenceAvailable?: boolean;
  onChangeManifest: (next: ClipManifest) => void;
  onApplyAndRerender?: () => void | Promise<void>;
  applying?: boolean;
  disabled?: boolean;
  compact?: boolean;
}

const LOW_CONFIDENCE_THRESHOLD = 0.65;
const VERY_LOW_CONFIDENCE_THRESHOLD = 0.55;

function wordConfidence(w: WordItem): number {
  if (typeof w.confidence !== "number" || Number.isNaN(w.confidence)) {
    return 1.0;
  }
  return Math.max(0, Math.min(1, w.confidence));
}

function isWordCut(
  w: WordItem,
  trimStart: number,
  trimEnd: number | null | undefined,
  cuts: number[][]
): boolean {
  const mid = (w.start + w.end) / 2;
  if (mid < trimStart - 0.01) return true;
  if (typeof trimEnd === "number" && mid > trimEnd + 0.01) return true;
  return cuts.some(([cs, ce]) => mid >= cs - 0.01 && mid <= ce + 0.01);
}

export function TranscriptConfidenceEditor({
  manifest,
  originalWords,
  confidenceAvailable,
  onChangeManifest,
  onApplyAndRerender,
  applying = false,
  disabled = false,
  compact = false,
}: TranscriptConfidenceEditorProps) {
  const [onlyLowConf, setOnlyLowConf] = useState(false);
  const hasConfidenceData =
    confidenceAvailable ?? Boolean(manifest.captions?.confidence_available);

  const words = manifest.captions.words || [];
  const trimStart = Number(manifest.audio?.trim_start_sec ?? 0);
  const trimEnd = manifest.audio?.trim_end_sec ?? null;
  const cutIntervals = manifest.audio?.cut_intervals ?? [];

  const lowConfCount = useMemo(
    () =>
      hasConfidenceData
        ? words.filter((w) => wordConfidence(w) < LOW_CONFIDENCE_THRESHOLD).length
        : 0,
    [words, hasConfidenceData]
  );

  const cutCount = useMemo(
    () =>
      words.filter((w) => isWordCut(w, trimStart, trimEnd, cutIntervals)).length,
    [words, trimStart, trimEnd, cutIntervals]
  );

  const hasTrimChanges =
    trimStart > 0.02 || trimEnd !== null || cutIntervals.length > 0;

  const visibleEntries = useMemo(() => {
    const mapped = words.map((w, idx) => ({ w, idx }));
    if (!onlyLowConf) return mapped;
    return mapped.filter(({ w }) => wordConfidence(w) < LOW_CONFIDENCE_THRESHOLD);
  }, [words, onlyLowConf]);

  function updateWordAt(idx: number, patch: Partial<WordItem>) {
    const nextWords = [...words];
    nextWords[idx] = { ...nextWords[idx], ...patch };
    onChangeManifest({
      ...manifest,
      captions: { ...manifest.captions, words: nextWords },
    });
  }

  function handleSetTrimStart(w: WordItem) {
    onChangeManifest({
      ...manifest,
      audio: {
        ...manifest.audio,
        trim_start_sec: Number(Math.max(0, w.start).toFixed(3)),
      },
    });
  }

  function handleSetTrimEnd(w: WordItem) {
    onChangeManifest({
      ...manifest,
      audio: {
        ...manifest.audio,
        trim_end_sec: Number(Math.max(0.2, w.end).toFixed(3)),
      },
    });
  }

  function handleToggleWordCut(w: WordItem) {
    const mid = (w.start + w.end) / 2;
    const existingIdx = cutIntervals.findIndex(
      ([cs, ce]) => mid >= cs - 0.01 && mid <= ce + 0.01
    );
    const nextCuts =
      existingIdx >= 0
        ? cutIntervals.filter((_, i) => i !== existingIdx)
        : [
            ...cutIntervals,
            [Number(w.start.toFixed(3)), Number(w.end.toFixed(3))],
          ];
    onChangeManifest({
      ...manifest,
      audio: {
        ...manifest.audio,
        cut_intervals: nextCuts,
      },
    });
  }

  function handleResetTrim() {
    onChangeManifest({
      ...manifest,
      audio: {
        ...manifest.audio,
        trim_start_sec: 0,
        trim_end_sec: null,
        cut_intervals: [],
      },
      captions: originalWords
        ? { ...manifest.captions, words: structuredClone(originalWords) }
        : manifest.captions,
    });
  }

  return (
    <div className="space-y-3">
      {/* Header & Confidence Summary */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-[#181715]">
            Transcript &amp; Trim-by-Text ({words.length} words)
          </span>
          {!hasConfidenceData ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-[#EAE5DC] px-2.5 py-0.5 font-mono text-[10px] font-medium text-[#5E5A53]">
              Word confidence unavailable on cloud STT
            </span>
          ) : lowConfCount > 0 ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-[#E54826]/12 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#E54826]">
              <AlertTriangle className="h-3 w-3" />
              {lowConfCount} low-confidence (&lt;0.65)
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full bg-[#168457]/12 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#168457]">
              <CheckCircle2 className="h-3 w-3" />
              High confidence
            </span>
          )}
          {cutCount > 0 && (
            <span className="inline-flex items-center gap-1 rounded-full bg-[#E54826]/12 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#E54826]">
              <Scissors className="h-3 w-3" />
              {cutCount} trimmed
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {lowConfCount > 0 && (
            <button
              type="button"
              onClick={() => setOnlyLowConf((v) => !v)}
              className={`rounded-full px-2.5 py-1 font-mono text-[10px] font-semibold transition-colors ${
                onlyLowConf
                  ? "bg-[#D97706] text-white"
                  : "bg-[#EAE5DC] text-[#5E5A53] hover:text-[#181715]"
              }`}
            >
              {onlyLowConf ? "Showing Flagged" : "Filter Low Conf"}
            </button>
          )}
          {(hasTrimChanges ||
            (originalWords && originalWords.length > words.length)) && (
            <button
              type="button"
              onClick={handleResetTrim}
              className="inline-flex items-center gap-1 rounded-full bg-[#EAE5DC] px-2.5 py-1 font-mono text-[10px] font-semibold text-[#5E5A53] hover:text-[#181715]"
            >
              <RotateCcw className="h-3 w-3" />
              Reset Trim
            </button>
          )}
        </div>
      </div>

      {/* Active Trim Span Strip */}
      {hasTrimChanges && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#E54826]/25 bg-[#E54826]/8 px-3 py-2 font-mono text-[11px] text-[#181715]">
          <span>
            Keep window:{" "}
            <strong>
              {trimStart.toFixed(1)}s →{" "}
              {trimEnd !== null ? `${trimEnd.toFixed(1)}s` : "end"}
            </strong>
            {cutIntervals.length > 0
              ? ` • ${cutIntervals.length} middle cut${cutIntervals.length > 1 ? "s" : ""}`
              : ""}
          </span>
          <span className="text-[10px] text-[#5E5A53]">
            Non-destructive video + caption trim
          </span>
        </div>
      )}

      {/* Scrollable Word List */}
      <div
        className={`${compact ? "max-h-56" : "max-h-72"} space-y-1.5 overflow-y-auto pr-1`}
      >
        {visibleEntries.length === 0 ? (
          <p className="rounded-xl bg-[#EAE5DC]/60 px-3 py-4 text-center text-xs text-[#5E5A53]">
            No flagged low-confidence words remaining.
          </p>
        ) : (
          visibleEntries.map(({ w, idx }) => {
            const conf = wordConfidence(w);
            const isLow = hasConfidenceData && conf < LOW_CONFIDENCE_THRESHOLD;
            const isVeryLow = hasConfidenceData && conf < VERY_LOW_CONFIDENCE_THRESHOLD;
            const cut = isWordCut(w, trimStart, trimEnd, cutIntervals);
            const isStartBoundary =
              trimStart > 0.01 && Math.abs(trimStart - w.start) < 0.02;
            const isEndBoundary =
              typeof trimEnd === "number" && Math.abs(trimEnd - w.end) < 0.02;

            return (
              <div
                key={`${w.id}-${idx}`}
                className={`flex flex-wrap items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs transition-colors ${
                  cut
                    ? "border-[#181715]/10 bg-[#EAE5DC]/40 opacity-55"
                    : isLow
                      ? "border-[#E54826]/45 bg-[#E54826]/8"
                      : "border-[#181715]/10 bg-[#EAE5DC]/65"
                }`}
              >
                <input
                  type="text"
                  value={w.word}
                  disabled={disabled}
                  onChange={(e) =>
                    updateWordAt(idx, { word: e.target.value, confidence: 1.0 })
                  }
                  className={`min-h-[44px] sm:min-h-0 w-28 rounded-lg border border-[#181715]/12 bg-[#FCFBF8] px-2.5 py-1.5 sm:py-1 text-base sm:text-xs text-[#181715] outline-none focus:border-[#E54826] ${
                    cut
                      ? "line-through text-[#5E5A53]"
                      : isLow
                        ? "underline decoration-[#E54826] decoration-wavy underline-offset-4"
                        : ""
                  }`}
                />

                <span className="font-mono text-[10px] tabular-nums text-[#5E5A53]">
                  {w.start.toFixed(2)}s
                </span>

                {isLow && (
                  <span
                    title="Low STT recognition confidence — edit word to verify"
                    className={`rounded-full px-1.5 py-0.5 font-mono text-[9px] font-bold tabular-nums ${
                      isVeryLow
                        ? "bg-[#E54826]/15 text-[#E54826]"
                        : "bg-[#D97706]/15 text-[#D97706]"
                    }`}
                  >
                    {Math.round(conf * 100)}%
                  </span>
                )}

                <label className="flex items-center gap-1 text-[10px] font-medium text-[#5E5A53] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(w.emphasis)}
                    disabled={disabled}
                    onChange={(e) =>
                      updateWordAt(idx, { emphasis: e.target.checked })
                    }
                    className="accent-[#E54826]"
                  />
                  Pop
                </label>

                <div className="ml-auto flex items-center gap-1">
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => handleSetTrimStart(w)}
                    title="Trim clip to start at this word"
                    className={`min-h-[44px] sm:min-h-0 rounded-md px-2.5 sm:px-1.5 py-1 sm:py-0.5 font-mono text-[11px] sm:text-[10px] transition-colors ${
                      isStartBoundary
                        ? "bg-[#181715] text-[#FCFBF8] font-semibold"
                        : "border border-[#181715]/15 bg-[#FCFBF8] text-[#5E5A53] hover:border-[#181715]/40 hover:text-[#181715]"
                    }`}
                  >
                    Start
                  </button>
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => handleSetTrimEnd(w)}
                    title="Trim clip to end after this word"
                    className={`min-h-[44px] sm:min-h-0 rounded-md px-2.5 sm:px-1.5 py-1 sm:py-0.5 font-mono text-[11px] sm:text-[10px] transition-colors ${
                      isEndBoundary
                        ? "bg-[#181715] text-[#FCFBF8] font-semibold"
                        : "border border-[#181715]/15 bg-[#FCFBF8] text-[#5E5A53] hover:border-[#181715]/40 hover:text-[#181715]"
                    }`}
                  >
                    End
                  </button>
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => handleToggleWordCut(w)}
                    title={cut ? "Restore this word" : "Cut this word from clip"}
                    className={`min-h-[44px] sm:min-h-0 rounded-md px-2.5 sm:px-1.5 py-1 sm:py-0.5 font-mono text-[11px] sm:text-[10px] transition-colors ${
                      cut
                        ? "bg-[#E54826] text-white font-semibold"
                        : "border border-[#181715]/15 bg-[#FCFBF8] text-[#5E5A53] hover:border-[#E54826] hover:text-[#E54826]"
                    }`}
                  >
                    {cut ? "Restore" : "Cut"}
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>

      {onApplyAndRerender && (
        <div className="flex justify-end pt-1">
          <button
            type="button"
            disabled={disabled || applying}
            onClick={() => void onApplyAndRerender()}
            className="clay-button clay-button-rec px-4 py-2 text-xs"
          >
            {applying ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            {applying ? "Applying Transcript & Trim…" : "Apply Edits & Re-Render"}
          </button>
        </div>
      )}
    </div>
  );
}
