"use client";

import { useEffect, useState } from "react";
import { Check, Clapperboard, Lock } from "lucide-react";
import { getTemplates } from "@/lib/api";
import { CaptionTemplateSpec, TemplateMode } from "@/types/manifest";

type FilterTab = "all" | "classic" | "hindi_hinglish" | "depth";

const FILTER_TABS: { id: FilterTab; label: string }[] = [
  { id: "all", label: "All (10)" },
  { id: "classic", label: "Classic" },
  { id: "hindi_hinglish", label: "Hindi / Hinglish" },
  { id: "depth", label: "Depth Behind Speaker" },
];

const CSS_FONT_MAP: Record<string, string> = {
  "Montserrat Black": "var(--font-tpl-montserrat), sans-serif",
  "Montserrat ExtraBold": "var(--font-tpl-montserrat), sans-serif",
  Montserrat: "var(--font-tpl-montserrat), sans-serif",
  Inter: "var(--font-tpl-inter), sans-serif",
  Anton: "var(--font-tpl-anton), sans-serif",
  "Bebas Neue": "var(--font-tpl-bebas), sans-serif",
  "Luckiest Guy": "var(--font-tpl-luckiest), sans-serif",
  "Playfair Display": "var(--font-tpl-playfair), serif",
  "DM Serif Display": "var(--font-tpl-dmserif), serif",
  "Rock Salt": "var(--font-tpl-rocksalt), cursive",
  Poppins: "var(--font-tpl-poppins), sans-serif",
  "Noto Sans Devanagari SemiBold": "var(--font-devanagari), sans-serif",
  "Noto Sans Devanagari": "var(--font-devanagari), sans-serif",
};

const FALLBACK_TEMPLATES: CaptionTemplateSpec[] = [
  {
    schema_version: "2.0",
    template_id: "hormozi_punch",
    name: "Hormozi Punch",
    tagline: "ALL CAPS bold white-to-yellow punch with 9px outline.",
    tier: "free",
    category: "classic",
    case_transform: "upper",
    max_words_per_line: 3,
    latin: { font_name: "Montserrat Black", font_size: 86 },
    devanagari: { font_name: "Poppins", font_size: 94 },
    colors: { primary_hex: "#FFFFFF", active_hex: "#FFE600", accent_hex: "#FFE600", outline_hex: "#000000", pill_palette_hex: [] },
    style: { outline: 9, shadow: 3, blur: 0, active_scale_pct: 108, animation: "pop_in", has_pill_layer: false, has_depth_hero: false, has_top_teaser: false },
  },
  {
    schema_version: "2.0",
    template_id: "hormozi_box",
    name: "Hormozi Box",
    tagline: "Rotating colored pill box behind spoken word.",
    tier: "free",
    category: "classic",
    case_transform: "upper",
    max_words_per_line: 3,
    latin: { font_name: "Montserrat ExtraBold", font_size: 82 },
    devanagari: { font_name: "Mukta", font_size: 90 },
    colors: { primary_hex: "#FFFFFF", active_hex: "#FFFFFF", accent_hex: "#E54826", outline_hex: "#000000", pill_palette_hex: ["#E54826", "#7C3AED", "#2563EB", "#168457"] },
    style: { outline: 4, shadow: 2, blur: 0, active_scale_pct: 100, animation: "pill_box", has_pill_layer: true, has_depth_hero: false, has_top_teaser: false },
  },
  {
    schema_version: "2.0",
    template_id: "ali_clean",
    name: "Ali Clean",
    tagline: "Calm sentence case with opacity focus, zero bounce.",
    tier: "free",
    category: "classic",
    case_transform: "sentence",
    max_words_per_line: 4,
    latin: { font_name: "Inter", font_size: 78 },
    devanagari: { font_name: "Noto Sans Devanagari SemiBold", font_size: 86 },
    colors: { primary_hex: "#FFFFFF", active_hex: "#FFFFFF", accent_hex: "#FFFFFF", outline_hex: "#000000", pill_palette_hex: [] },
    style: { outline: 0, shadow: 0, blur: 0, active_scale_pct: 100, animation: "none", has_pill_layer: false, has_depth_hero: false, has_top_teaser: false },
  },
  {
    schema_version: "2.0",
    template_id: "iman_editorial",
    name: "Iman Editorial",
    tagline: "Lowercase warm cream with gold weight shift.",
    tier: "free",
    category: "classic",
    case_transform: "lower",
    max_words_per_line: 4,
    latin: { font_name: "Montserrat", font_size: 80 },
    devanagari: { font_name: "Hind", font_size: 88 },
    colors: { primary_hex: "#F7F5F0", active_hex: "#E5B84B", accent_hex: "#E5B84B", outline_hex: "#181715", pill_palette_hex: [] },
    style: { outline: 0, shadow: 2, blur: 3, active_scale_pct: 100, animation: "weight_shift", has_pill_layer: false, has_depth_hero: false, has_top_teaser: false },
  },
  {
    schema_version: "2.0",
    template_id: "devin_glow",
    name: "Devin Glow",
    tagline: "Fluorescent cyan halo glow with smooth fade.",
    tier: "free",
    category: "classic",
    case_transform: "upper",
    max_words_per_line: 3,
    latin: { font_name: "Montserrat Black", font_size: 88 },
    devanagari: { font_name: "Poppins", font_size: 96 },
    colors: { primary_hex: "#FFFFFF", active_hex: "#38BDF8", accent_hex: "#38BDF8", outline_hex: "#0EA5E9", pill_palette_hex: [] },
    style: { outline: 6, shadow: 0, blur: 12, active_scale_pct: 105, animation: "glow_float", has_pill_layer: false, has_depth_hero: false, has_top_teaser: false },
  },
  {
    schema_version: "2.0",
    template_id: "beast_pop",
    name: "Beast Pop",
    tagline: "Chunky comic pop scaling +18% on impact.",
    tier: "free",
    category: "classic",
    case_transform: "upper",
    max_words_per_line: 2,
    latin: { font_name: "Luckiest Guy", font_size: 96 },
    devanagari: { font_name: "Baloo 2", font_size: 102 },
    colors: { primary_hex: "#FFFFFF", active_hex: "#38BDF8", accent_hex: "#FACC15", outline_hex: "#000000", pill_palette_hex: [] },
    style: { outline: 11, shadow: 5, blur: 0, active_scale_pct: 118, animation: "scale_pop", has_pill_layer: false, has_depth_hero: false, has_top_teaser: false },
  },
  {
    schema_version: "2.0",
    template_id: "shamani_serif",
    name: "Shamani Serif",
    tagline: "Editorial serif + red emphasis hit + teaser bar.",
    tier: "free",
    category: "hindi_hinglish",
    case_transform: "none",
    max_words_per_line: 2,
    latin: { font_name: "Playfair Display", font_size: 84, emphasis_font_name: "Anton" },
    devanagari: { font_name: "Rozha One", font_size: 94, emphasis_font_name: "Teko" },
    colors: { primary_hex: "#FCFBF8", active_hex: "#EF4444", accent_hex: "#EF4444", outline_hex: "#000000", pill_palette_hex: [] },
    style: { outline: 4, shadow: 3, blur: 0, active_scale_pct: 110, animation: "serif_rise", has_pill_layer: false, has_depth_hero: false, has_top_teaser: true },
  },
  {
    schema_version: "2.0",
    template_id: "desi_podcast_pill",
    name: "Desi Podcast Pill",
    tagline: "Translucent capsule tuned for Devanagari & Hinglish.",
    tier: "free",
    category: "hindi_hinglish",
    case_transform: "none",
    max_words_per_line: 3,
    latin: { font_name: "Poppins", font_size: 78 },
    devanagari: { font_name: "Noto Sans Devanagari", font_size: 86 },
    colors: { primary_hex: "#FCFBF8", active_hex: "#FCC934", accent_hex: "#E54826", outline_hex: "#000000", pill_palette_hex: [], pill_bg_hex: "#171614", pill_bg_opacity: 0.78 },
    style: { outline: 2, shadow: 1, blur: 0, active_scale_pct: 104, animation: "capsule_slide", has_pill_layer: true, has_depth_hero: false, has_top_teaser: false },
  },
  {
    schema_version: "2.0",
    template_id: "eclipse_depth",
    name: "Eclipse Depth",
    tagline: "240px headline behind speaker + crisp front captions.",
    tier: "paid",
    category: "depth",
    case_transform: "upper",
    max_words_per_line: 4,
    latin: { font_name: "Inter", font_size: 68 },
    devanagari: { font_name: "Noto Sans Devanagari", font_size: 76 },
    colors: { primary_hex: "#FFFFFF", active_hex: "#FEF08A", accent_hex: "#FEF08A", outline_hex: "#171614", pill_palette_hex: [] },
    style: { outline: 3, shadow: 2, blur: 0, active_scale_pct: 100, animation: "depth_slam", has_pill_layer: false, has_depth_hero: true, has_top_teaser: false },
    depth: { latin_hero_font: "Anton", latin_hero_size: 240, devanagari_hero_font: "Teko", hero_colors_hex: ["#FFFFFF", "#FEF08A"] },
  },
  {
    schema_version: "2.0",
    template_id: "monument_kumar_depth",
    name: "Monument / Kumar Depth",
    tagline: "220px hero behind subject with Lime or Crimson variants.",
    tier: "paid",
    category: "depth",
    case_transform: "upper",
    max_words_per_line: 3,
    latin: { font_name: "Inter", font_size: 68, emphasis_font_name: "Rock Salt" },
    devanagari: { font_name: "Mukta", font_size: 76, emphasis_font_name: "Kalam" },
    colors: { primary_hex: "#FCFBF8", active_hex: "#A3E635", accent_hex: "#A3E635", outline_hex: "#171614", pill_palette_hex: [] },
    style: { outline: 3, shadow: 2, blur: 0, active_scale_pct: 104, animation: "depth_slam", has_pill_layer: false, has_depth_hero: true, has_top_teaser: false },
    depth: {
      latin_hero_font: "Bebas Neue",
      latin_hero_size: 220,
      devanagari_hero_font: "Rozha One",
      hero_colors_hex: ["#A3E635", "#DC2626"],
      variants: {
        monument: { accent_hex: "#A3E635", latin_hero_font: "Bebas Neue" },
        kumar: { accent_hex: "#DC2626", latin_hero_font: "DM Serif Display" },
      },
    },
  },
];

function TemplateSpecimen({
  tpl,
  variant,
}: {
  tpl: CaptionTemplateSpec;
  variant: "monument" | "kumar";
}) {
  const fontFamily = CSS_FONT_MAP[tpl.latin.font_name] || "var(--font-display), sans-serif";
  const tid = tpl.template_id;

  if (tid === "hormozi_box") {
    return (
      <div className="flex flex-col items-center justify-center gap-1 select-none">
        <div
          className="flex items-center gap-1.5 text-[13px] font-extrabold tracking-tight"
          style={{ fontFamily }}
        >
          <span className="text-white drop-shadow-[0_1.5px_0_#000]">STOP</span>
          <span className="rounded-[5px] bg-[#E54826] px-1.5 py-0.5 text-white shadow">
            SCROLLING
          </span>
        </div>
        <div className="flex items-center gap-1 text-[11px] font-extrabold" style={{ fontFamily }}>
          <span className="rounded-[5px] bg-[#7C3AED] px-1.5 py-0.5 text-white">RIGHT</span>
          <span className="text-white">NOW</span>
        </div>
      </div>
    );
  }

  if (tid === "ali_clean") {
    return (
      <div
        className="text-center text-[13px] font-bold tracking-tight"
        style={{ fontFamily }}
      >
        <span className="text-white/50">Build systems </span>
        <span className="text-white">that scale</span>
      </div>
    );
  }

  if (tid === "iman_editorial") {
    return (
      <div
        className="text-center text-[13px] tracking-tight"
        style={{ fontFamily }}
      >
        <span className="font-normal text-[#F7F5F0]/90">quietly </span>
        <span className="font-bold text-[#E5B84B] drop-shadow-[0_1px_4px_rgba(24,23,21,0.9)]">
          compound
        </span>
      </div>
    );
  }

  if (tid === "devin_glow") {
    return (
      <div
        className="text-center text-[14px] font-black uppercase tracking-tight"
        style={{
          fontFamily,
          color: "#FFFFFF",
          textShadow: "0 0 10px rgba(56,189,248,0.95), 0 0 18px rgba(14,165,233,0.8)",
        }}
      >
        WATCH <span className="text-[#38BDF8]">THIS</span>
      </div>
    );
  }

  if (tid === "beast_pop") {
    return (
      <div
        className="text-center text-[16px] uppercase tracking-wide"
        style={{
          fontFamily,
          textShadow: "0 2.5px 0 #000, -1px -1px 0 #000, 1px -1px 0 #000",
        }}
      >
        <span className="text-white">WIN </span>
        <span className="inline-block scale-110 text-[#FACC15]">BIG!</span>
      </div>
    );
  }

  if (tid === "shamani_serif") {
    return (
      <div className="flex flex-col items-center justify-center gap-0.5 select-none">
        <span className="rounded bg-white/15 px-1.5 py-0.5 font-mono text-[8px] text-white/80">
          TEASER HOOK
        </span>
        <div className="flex items-baseline gap-1.5">
          <span
            className="text-[14px] font-bold text-[#FCFBF8]"
            style={{ fontFamily: CSS_FONT_MAP["Playfair Display"] }}
          >
            Real
          </span>
          <span
            className="text-[19px] leading-none text-[#EF4444]"
            style={{ fontFamily: CSS_FONT_MAP["Anton"] }}
          >
            TRUTH
          </span>
        </div>
        <span className="font-devanagari text-[10px] text-[#FCFBF8]/80">कमाल है</span>
      </div>
    );
  }

  if (tid === "desi_podcast_pill") {
    return (
      <div className="flex flex-col items-center justify-center gap-1">
        <div
          className="rounded-xl bg-[#171614]/90 border border-white/15 px-2.5 py-1 text-center shadow"
          style={{ fontFamily }}
        >
          <span className="text-[12px] font-bold text-[#FCFBF8]">ज़िंदगी </span>
          <span className="text-[12px] font-bold text-[#FCC934]">बदल</span>
          <span className="text-[12px] font-bold text-[#E54826]"> दी</span>
        </div>
      </div>
    );
  }

  if (tid === "eclipse_depth") {
    return (
      <div className="relative flex h-full w-full flex-col items-center justify-between py-1 select-none">
        <div
          className="text-[26px] leading-none tracking-tight text-[#FEF08A]/90"
          style={{ fontFamily: CSS_FONT_MAP["Anton"] }}
        >
          FOCUS
        </div>
        <div className="h-3 w-8 rounded-full bg-[#2E2C28] border border-white/15 -mt-3 z-10" />
        <div
          className="text-[10px] font-bold text-white z-20"
          style={{ fontFamily }}
        >
          Clear front sub
        </div>
      </div>
    );
  }

  if (tid === "monument_kumar_depth") {
    const isKumar = variant === "kumar";
    const heroFont = isKumar
      ? CSS_FONT_MAP["DM Serif Display"]
      : CSS_FONT_MAP["Bebas Neue"];
    const heroColor = isKumar ? "#DC2626" : "#A3E635";
    return (
      <div className="relative flex h-full w-full flex-col items-center justify-between py-1 select-none">
        <div
          className="text-[24px] leading-none tracking-tight"
          style={{ fontFamily: heroFont, color: heroColor }}
        >
          {isKumar ? "Legacy" : "BUILD"}
        </div>
        <div className="h-3 w-8 rounded-full bg-[#2E2C28] border border-white/15 -mt-3 z-10" />
        <div
          className="text-[10px]"
          style={{
            fontFamily: isKumar ? CSS_FONT_MAP["Inter"] : CSS_FONT_MAP["Rock Salt"],
            color: "#FCFBF8",
          }}
        >
          {isKumar ? "clean story" : "raw edge"}
        </div>
      </div>
    );
  }

  // Default: hormozi_punch
  return (
    <div
      className="text-center text-[14px] font-black uppercase tracking-tight"
      style={{
        fontFamily,
        textShadow: "0 2px 0 #000, -1px -1px 0 #000, 1px -1px 0 #000",
      }}
    >
      <span className="text-white">90% </span>
      <span className="text-[#FFE600]">FAIL</span>
    </div>
  );
}

export function TemplatePickerGrid({
  selectedTemplateId,
  onSelectTemplate,
  templateMode = "single",
  onChangeTemplateMode,
  preferredTemplateIds = [],
  onChangePreferredTemplateIds,
  planTier = "free",
  selectedVariant = "monument",
  onSelectVariant,
  compact = false,
}: {
  selectedTemplateId: string;
  onSelectTemplate: (templateId: string) => void;
  templateMode?: TemplateMode;
  onChangeTemplateMode?: (mode: TemplateMode) => void;
  preferredTemplateIds?: string[];
  onChangePreferredTemplateIds?: (ids: string[]) => void;
  planTier?: string;
  selectedVariant?: "monument" | "kumar";
  onSelectVariant?: (variant: "monument" | "kumar") => void;
  compact?: boolean;
}) {
  const [templates, setTemplates] = useState<CaptionTemplateSpec[]>(FALLBACK_TEMPLATES);
  const [filter, setFilter] = useState<FilterTab>("all");

  useEffect(() => {
    getTemplates()
      .then((list) => {
        if (Array.isArray(list) && list.length >= 10) {
          setTemplates(list);
        }
      })
      .catch(() => {});
  }, []);

  const visible =
    filter === "all" ? templates : templates.filter((t) => t.category === filter);
  const isFree = (planTier || "free").toLowerCase() === "free";

  function handleTogglePreferred(tid: string) {
    if (!onChangePreferredTemplateIds) return;
    const exists = preferredTemplateIds.includes(tid);
    if (exists) {
      if (preferredTemplateIds.length <= 2) {
        onChangePreferredTemplateIds(preferredTemplateIds.filter((x) => x !== tid));
        return;
      }
      onChangePreferredTemplateIds(preferredTemplateIds.filter((x) => x !== tid));
      return;
    }
    if (preferredTemplateIds.length >= 4) {
      onChangePreferredTemplateIds([...preferredTemplateIds.slice(1), tid]);
      return;
    }
    onChangePreferredTemplateIds([...preferredTemplateIds, tid]);
  }

  const showVariantControls =
    (templateMode === "single" && selectedTemplateId === "monument_kumar_depth") ||
    (templateMode === "auto_preferred" && preferredTemplateIds.includes("monument_kumar_depth"));

  return (
    <div className="space-y-3">
      {onChangeTemplateMode && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-[#181715]">
            Template Strategy
          </span>
          <div className="clay-well flex flex-wrap sm:inline-flex gap-1 p-1 w-full sm:w-auto">
            {(
              [
                { id: "auto" as TemplateMode, label: "Auto Director" },
                { id: "auto_preferred" as TemplateMode, label: "Multi-Pick Auto (2–4)" },
                { id: "single" as TemplateMode, label: "Single Style" },
              ]
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onChangeTemplateMode(opt.id)}
                className={`min-h-[44px] md:min-h-0 flex-1 sm:flex-none rounded-xl px-3 py-1.5 font-mono text-[11px] font-semibold transition-all whitespace-nowrap ${
                  templateMode === opt.id
                    ? "bg-[#181715] text-[#FCFBF8] shadow-clay-sm"
                    : "text-[#5E5A53] hover:text-[#181715]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {templateMode === "auto" ? (
        <div className="clay-well p-4 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-bold text-[#181715]">
              <Clapperboard className="h-3.5 w-3.5 text-[#E54826]" />
              Two-Layer AI Auto Director Active
            </div>
            <span className="rounded-full bg-[#168457]/12 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#168457]">
              {isFree ? "Free Pool: 8 Styles • 1.0x" : "Full Pool: 10 Styles + Depth • 1.0x"}
            </span>
          </div>
          <p className="text-xs leading-relaxed text-[#5E5A53]">
            Per clip, the Director analyzes category, language (English, Hindi &amp; Hinglish), shot cuts, and portrait headroom, then plans 2–3 complementary styles across opening hooks, setup, and climax reveals
            {isFree
              ? " using the 8 classic & Hindi styles."
              : " — automatically triggering selective behind-speaker depth bursts on portrait clips."}
          </p>
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-[#181715]">
              {templateMode === "auto_preferred"
                ? `Pick 2–4 Preferred Styles (${preferredTemplateIds.length}/4 selected) — Full Director & Story Clipping Stay Active`
                : "Caption Style Lock (Full Director, Context Clipping & Polish Stay Active)"}
            </span>
            <div className="flex flex-wrap gap-1.5">
              {FILTER_TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilter(tab.id)}
                  className={`min-h-[44px] md:min-h-0 rounded-full px-3 md:px-2.5 py-1 font-mono text-[11px] md:text-[10px] font-semibold transition-colors ${
                    filter === tab.id
                      ? "bg-[#181715] text-[#FCFBF8]"
                      : "bg-[#EAE5DC] text-[#5E5A53] hover:text-[#181715]"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {templateMode === "auto_preferred" && preferredTemplateIds.length < 2 && (
            <p className="font-mono text-[11px] font-semibold text-[#D97706]">
              Select at least 2 styles (up to 4) for Multi-Pick Auto, or switch to Single Style.
            </p>
          )}

          <div
            data-testid="template-picker-list"
            className={`flex md:grid overflow-x-auto md:overflow-visible snap-x snap-mandatory gap-3 md:gap-2.5 pb-2 -mx-4 px-4 md:mx-0 md:px-0 md:pb-0 ${
              compact ? "md:grid-cols-2" : "md:grid-cols-3 lg:grid-cols-5"
            }`}
          >
            {visible.map((tpl) => {
              const prefIndex = preferredTemplateIds.indexOf(tpl.template_id);
              const isSelected =
                templateMode === "auto_preferred"
                  ? prefIndex >= 0
                  : selectedTemplateId === tpl.template_id;
              return (
                <button
                  key={tpl.template_id}
                  type="button"
                  title={tpl.director_role || tpl.tagline}
                  onClick={() => {
                    if (templateMode === "auto_preferred") {
                      handleTogglePreferred(tpl.template_id);
                    } else {
                      onSelectTemplate(tpl.template_id);
                    }
                  }}
                  className={`group flex w-[220px] shrink-0 snap-start md:w-auto flex-col justify-between rounded-2xl border p-2.5 text-left transition-all ${
                    isSelected
                      ? "border-[#E54826] bg-[#FCFBF8] ring-2 ring-[#E54826]/25 shadow-clay-sm"
                      : "border-[#181715]/10 bg-[#FCFBF8]/80 hover:border-[#181715]/25"
                  }`}
                >
                  <div className="relative mb-2 flex h-16 w-full items-center justify-center overflow-hidden rounded-xl bg-[#171614] px-2">
                    <TemplateSpecimen tpl={tpl} variant={selectedVariant} />
                    {tpl.tier === "paid" && (
                      <span className="absolute right-1.5 top-1.5 inline-flex items-center gap-0.5 rounded-full bg-[#D97706] px-1.5 py-0.5 font-mono text-[9px] font-bold uppercase text-[#FCFBF8]">
                        <Lock className="h-2.5 w-2.5" />
                        Paid
                      </span>
                    )}
                    {isSelected && (
                      <span className="absolute left-1.5 top-1.5 flex h-4 w-4 items-center justify-center rounded-full bg-[#E54826] text-[10px] font-bold text-white">
                        {templateMode === "auto_preferred" ? prefIndex + 1 : <Check className="h-2.5 w-2.5" />}
                      </span>
                    )}
                  </div>

                  <div className="space-y-0.5">
                    <p className="truncate font-display text-xs font-bold text-[#181715]">
                      {tpl.name}
                    </p>
                    <p className="line-clamp-2 text-[10px] leading-snug text-[#5E5A53]">
                      {tpl.director_role || tpl.tagline}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>
        </>
      )}

      {showVariantControls && onSelectVariant && (
        <div className="clay-well flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 text-xs">
          <span className="font-medium text-[#181715]">Depth Accent Variant:</span>
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => onSelectVariant("monument")}
              className={`min-h-[44px] md:min-h-0 rounded-full px-3 py-1 font-mono text-[11px] font-semibold ${
                selectedVariant === "monument"
                  ? "bg-[#181715] text-[#A3E635]"
                  : "bg-[#FCFBF8] text-[#5E5A53]"
              }`}
            >
              Monument (Lime + Script)
            </button>
            <button
              type="button"
              onClick={() => onSelectVariant("kumar")}
              className={`min-h-[44px] md:min-h-0 rounded-full px-3 py-1 font-mono text-[11px] font-semibold ${
                selectedVariant === "kumar"
                  ? "bg-[#181715] text-[#EF4444]"
                  : "bg-[#FCFBF8] text-[#5E5A53]"
              }`}
            >
              Kumar (Crimson Serif)
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
