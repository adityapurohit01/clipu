"use client";

import { Sparkles } from "lucide-react";
import { getLookMascotSrc } from "@/lib/mascots";
import { LookPresetSummary } from "@/types/manifest";

const ACCENT_SWATCHES = ["#F5C451", "#E5E7EB", "#E8FF47", "#4A0E1B", "#2563EB", "#7C3AED", "#E85D4A", "#1F5FA8"];

interface LookPresetCarouselProps {
  looks: LookPresetSummary[];
  selectedLookId: string;
  onSelectLook: (lookId: string, defaultAccent?: string) => void;
  selectedAccentColor: string;
  onSelectAccentColor: (hex: string) => void;
}

export function LookPresetCarousel({
  looks,
  selectedLookId,
  onSelectLook,
  selectedAccentColor,
  onSelectAccentColor,
}: LookPresetCarouselProps) {
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Sparkles className="h-3.5 w-3.5 text-[#E54826]" />
          <span className="text-xs font-bold text-[#181715]">
            Art-Directed Look Presets (Full Editorial Director + Complete-Moment Clipping on All Looks)
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {ACCENT_SWATCHES.map((hex) => {
            const active = selectedAccentColor.toUpperCase() === hex.toUpperCase();
            return (
              <button
                key={hex}
                type="button"
                onClick={() => onSelectAccentColor(hex)}
                aria-label={`Accent color ${hex}`}
                className={`h-7 w-7 min-h-[28px] rounded-full border transition-transform ${
                  active ? "scale-110 border-[#181715] ring-2 ring-[#E54826]/50" : "border-[#181715]/20"
                }`}
                style={{ backgroundColor: hex }}
              />
            );
          })}
        </div>
      </div>

      <div className="flex gap-2.5 overflow-x-auto pb-2 snap-x snap-mandatory">
        {!looks.some((l) => l.preset_id === "auto") && (
          <button
            type="button"
            onClick={() => onSelectLook("auto", "")}
            className={`snap-start shrink-0 w-[196px] min-h-[88px] rounded-2xl border p-3 text-left transition-all ${
              selectedLookId === "auto"
                ? "border-[#E54826] bg-[#E54826]/10 shadow-clay-sm"
                : "border-[#181715]/12 bg-[#FCFBF8] hover:border-[#181715]/30"
            }`}
          >
            <div className="flex items-center justify-between gap-1.5">
              <div className="flex items-center gap-2 min-w-0">
                <img
                  src="/mascots/hero.webp"
                  alt="Auto Smart Director mascot"
                  className="h-8 w-8 shrink-0 object-contain"
                />
                <span className="font-display text-xs font-bold text-[#181715]">Auto Director</span>
              </div>
              <span className="rounded-full bg-[#181715] px-2 py-0.5 font-mono text-[9px] font-bold text-[#FCFBF8]">
                SMART
              </span>
            </div>
            <p className="mt-1 line-clamp-2 text-[11px] text-[#5E5A53]">
              Matches comedy, movie, song, cartoon &amp; podcast automatically
            </p>
          </button>
        )}

        <button
          type="button"
          onClick={() => onSelectLook("classic", "")}
          className={`snap-start shrink-0 w-[168px] min-h-[88px] rounded-2xl border p-3 text-left transition-all ${
            selectedLookId === "classic"
              ? "border-[#E54826] bg-[#E54826]/8 shadow-clay-sm"
              : "border-[#181715]/12 bg-[#FCFBF8] hover:border-[#181715]/30"
          }`}
        >
          <div className="flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-2 min-w-0">
              <img
                src={getLookMascotSrc("classic")}
                alt="Classic Clipu look mascot"
                className="h-8 w-8 shrink-0 object-contain"
              />
              <span className="font-display text-xs font-bold text-[#181715]">Classic</span>
            </div>
            <span className="rounded-full bg-[#EAE5DC] px-2 py-0.5 font-mono text-[9px] text-[#5E5A53]">
              9:16
            </span>
          </div>
          <p className="mt-1 line-clamp-2 text-[11px] text-[#5E5A53]">
            Clean template-driven talking head
          </p>
        </button>

        {looks.map((look) => {
          const active = selectedLookId === look.preset_id;
          return (
            <button
              key={look.preset_id}
              type="button"
              onClick={() => onSelectLook(look.preset_id, look.accent_hex)}
              className={`snap-start shrink-0 w-[184px] min-h-[88px] rounded-2xl border p-3 text-left transition-all ${
                active
                  ? "border-[#E54826] bg-[#E54826]/8 shadow-clay-sm"
                  : "border-[#181715]/12 bg-[#FCFBF8] hover:border-[#181715]/30"
              }`}
            >
              <div className="flex items-center justify-between gap-1.5">
                <div className="flex items-center gap-2 min-w-0">
                  <img
                    src={getLookMascotSrc(look.preset_id)}
                    alt={`${look.display_name} mascot`}
                    className="h-8 w-8 shrink-0 object-contain"
                  />
                  <span className="truncate font-display text-xs font-bold text-[#181715]">
                    {look.display_name}
                  </span>
                </div>
                <span
                  className="h-3 w-3 shrink-0 rounded-full border border-black/20"
                  style={{ backgroundColor: look.accent_hex }}
                />
              </div>
              <p className="mt-1 line-clamp-2 text-[10px] leading-snug text-[#5E5A53]">
                {look.tagline}
              </p>
              <div className="mt-2 flex flex-wrap gap-1">
                <span className="rounded-full bg-[#EAE5DC] px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[#181715]">
                  {look.is_faceless ? "Faceless / Script" : "Talking Head"}
                </span>
                <span className="rounded-full bg-[#FCFBF8] border border-[#181715]/10 px-1.5 py-0.5 font-mono text-[9px] text-[#5E5A53]">
                  {look.supported_aspects.join(" · ")}
                </span>
                {look.is_custom && (
                  <span className="rounded-full bg-[#168457]/12 px-1.5 py-0.5 font-mono text-[9px] font-bold text-[#168457]">
                    Cloned
                  </span>
                )}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
