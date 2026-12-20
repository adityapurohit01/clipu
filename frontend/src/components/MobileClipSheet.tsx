"use client";

import { Check, Copy, FileText, X } from "lucide-react";
import { mediaUrl } from "@/lib/api";
import { ClipSummary, EpisodePack } from "@/types/manifest";

function formatMMSS(sec: number): string {
  const clamped = Math.min(180, Math.max(0, Math.round(sec)));
  return `${Math.floor(clamped / 60)}:${String(clamped % 60).padStart(2, "0")}`;
}

export function MobileClipSheet({
  open,
  onClose,
  clips,
  selectedIndex,
  onSelectClip,
  episodePack,
  copiedKey,
  onCopy,
}: {
  open: boolean;
  onClose: () => void;
  clips: ClipSummary[];
  selectedIndex: number;
  onSelectClip: (idx: number) => void;
  episodePack?: EpisodePack | null;
  copiedKey: string | null;
  onCopy: (key: string, text: string) => Promise<void>;
}) {
  if (!open) return null;

  return (
    <div
      data-testid="mobile-clip-switcher-sheet"
      className="lg:hidden fixed inset-0 z-50 flex flex-col justify-end bg-[#181715]/55 backdrop-blur-sm"
    >
      <div className="clay-card max-h-[82dvh] rounded-b-none rounded-t-[24px] flex flex-col overflow-hidden">
        <div className="flex items-center justify-between border-b border-[#181715]/10 px-4 py-3">
          <p className="font-display text-sm font-bold text-[#181715]">
            Switch Clip ({selectedIndex + 1} / {clips.length})
          </p>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close clip switcher"
            className="clay-pill min-h-[44px] min-w-[44px] justify-center text-[#181715]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3 pb-[max(1rem,env(safe-area-inset-bottom))]">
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
                onClick={() => {
                  onSelectClip(idx);
                  onClose();
                }}
                className={`clay-well flex w-full min-h-[60px] items-center gap-3 p-2.5 text-left transition-all ${
                  active ? "ring-2 ring-[#E54826] bg-[#FCFBF8]" : ""
                }`}
              >
                <div className="h-14 w-9 shrink-0 overflow-hidden rounded-lg bg-[#171614]">
                  {thumbUrl ? (
                    <img
                      src={thumbUrl}
                      alt={c.hook_title}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full items-center justify-center font-mono text-[9px] text-white/50">
                      9:16
                    </div>
                  )}
                </div>
                <div className="min-w-0 flex-1 space-y-0.5">
                  <div className="flex items-center justify-between font-mono text-[10px]">
                    <span className="font-bold text-[#E54826]">
                      Clip {idx + 1} • {c.virality_score} pts
                    </span>
                    <span className="text-[#5E5A53]">{formatMMSS(c.duration_sec)}</span>
                  </div>
                  <p className="truncate text-xs font-bold text-[#181715]">{c.hook_title}</p>
                </div>
              </button>
            );
          })}

          {episodePack && (
            <div className="clay-well p-3.5 space-y-2.5 mt-4">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 font-display text-xs font-bold text-[#181715]">
                  <FileText className="h-3.5 w-3.5 text-[#E54826]" />
                  Episode Pack
                </span>
                <button
                  type="button"
                  onClick={() =>
                    void onCopy(
                      "mob_ep_all",
                      [
                        (episodePack.youtube_chapters || [])
                          .map((c) => `${c.timestamp} ${c.title}`)
                          .join("\n"),
                        episodePack.show_notes,
                        episodePack.linkedin_post,
                        (episodePack.x_thread || [])
                          .map((t, i) => `${i + 1}/ ${t.replace(/^\s*\d+\s*[/.)\-:]\s*/, "")}`)
                          .join("\n\n"),
                      ]
                        .filter(Boolean)
                        .join("\n\n---\n\n")
                    )
                  }
                  className="clay-pill min-h-[44px] px-3 py-1 font-mono text-[11px] font-semibold text-[#181715]"
                >
                  {copiedKey === "mob_ep_all" ? (
                    <Check className="h-3.5 w-3.5 text-[#168457]" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                  {copiedKey === "mob_ep_all" ? "Copied All" : "Copy Episode Pack"}
                </button>
              </div>
              <p className="text-xs text-[#5E5A53] line-clamp-3">{episodePack.show_notes}</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
