"use client";

import { useState } from "react";
import {
  Bookmark,
  ChevronDown,
  Eye,
  Layers,
  Loader2,
  Lock,
  RefreshCw,
  Sliders,
  Trash2,
  Upload,
} from "lucide-react";
import {
  BrandKit,
  CustomFontItem,
  DepthHeroBeat,
  DepthRenderMode,
  WordItem,
} from "@/types/manifest";

const BRAND_FONTS = [
  "Anton",
  "Montserrat",
  "Inter",
  "Bebas Neue",
  "Poppins",
  "Playfair Display",
  "DM Serif Display",
  "Noto Sans Devanagari",
];

interface DepthStyleDrawerProps {
  planTier: string;
  isDepthTemplate: boolean;
  isExpired: boolean;
  depthRenderMode: DepthRenderMode;
  onChangeDepthRenderMode: (m: DepthRenderMode) => void;
  heroYOffset: number;
  onChangeHeroYOffset: (v: number) => void;
  heroScale: number;
  onChangeHeroScale: (v: number) => void;
  feather: number;
  onChangeFeather: (v: number) => void;
  choke: number;
  onChangeChoke: (v: number) => void;
  showSafeZones: boolean;
  onToggleSafeZones: () => void;
  brandOverrides: {
    font_name: string;
    primary_hex: string;
    active_hex: string;
    outline: number;
    custom_font_id?: string;
    custom_font_object_key?: string;
  };
  onChangeBrandOverrides: (next: {
    font_name: string;
    primary_hex: string;
    active_hex: string;
    outline: number;
    custom_font_id?: string;
    custom_font_object_key?: string;
  }) => void;
  brandKits: BrandKit[];
  onSaveBrandKit: (name: string) => Promise<void>;
  onDeleteBrandKit: (kitId: string) => Promise<void>;
  customFonts?: CustomFontItem[];
  onUploadCustomFont?: (file: File) => Promise<void>;
  onDeleteCustomFont?: (fontId: string) => Promise<void>;
  beats: DepthHeroBeat[];
  words: WordItem[];
  onToggleBeatWord: (word: WordItem) => void;
  onToggleExistingBeat: (idx: number) => void;
  onRerenderHd: () => Promise<void>;
  rerendering: boolean;
}

export function DepthStyleDrawer({
  planTier,
  isDepthTemplate,
  isExpired,
  depthRenderMode,
  onChangeDepthRenderMode,
  heroYOffset,
  onChangeHeroYOffset,
  heroScale,
  onChangeHeroScale,
  feather,
  onChangeFeather,
  choke,
  onChangeChoke,
  showSafeZones,
  onToggleSafeZones,
  brandOverrides,
  onChangeBrandOverrides,
  brandKits,
  onSaveBrandKit,
  onDeleteBrandKit,
  customFonts = [],
  onUploadCustomFont,
  onDeleteCustomFont,
  beats,
  words,
  onToggleBeatWord,
  onToggleExistingBeat,
  onRerenderHd,
  rerendering,
}: DepthStyleDrawerProps) {
  const [open, setOpen] = useState(false);
  const [kitName, setKitName] = useState("");
  const [savingKit, setSavingKit] = useState(false);
  const [uploadingFont, setUploadingFont] = useState(false);
  const [fontUploadError, setFontUploadError] = useState<string | null>(null);
  const isPro = planTier.toLowerCase() === "pro";

  const activeWordStarts = new Set(
    beats.filter((b) => !b.promote_to_front).map((b) => Math.round(b.start_sec * 10))
  );

  async function handleSaveKitClick() {
    if (!kitName.trim()) return;
    setSavingKit(true);
    try {
      await onSaveBrandKit(kitName.trim());
      setKitName("");
    } finally {
      setSavingKit(false);
    }
  }

  return (
    <div className="clay-well overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between px-4 py-3 text-left transition-colors hover:bg-[#EAE5DC]/60"
      >
        <div className="flex items-center gap-2">
          <Sliders className="h-4 w-4 text-[#E54826]" />
          <span className="font-display text-sm font-bold text-[#181715]">
            Adjust Depth &amp; Style
          </span>
          <span className="rounded-full bg-[#FCFBF8] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#5E5A53] border border-[#181715]/10">
            {depthRenderMode === "hero_only"
              ? "Hero Words Only"
              : depthRenderMode === "full_behind"
              ? "Full Behind"
              : "Front Only"}
          </span>
        </div>
        <ChevronDown
          className={`h-4 w-4 text-[#5E5A53] transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>

      {open && (
        <div className="space-y-4 border-t border-[#181715]/10 p-4">
          {/* 1. Depth Mode Selector */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-xs font-semibold text-[#181715]">
                <Layers className="h-3.5 w-3.5 text-[#E54826]" />
                1. Depth Mode
              </span>
              <button
                type="button"
                onClick={onToggleSafeZones}
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold transition-colors ${
                  showSafeZones
                    ? "bg-[#168457] text-[#FCFBF8]"
                    : "bg-[#FCFBF8] text-[#5E5A53] border border-[#181715]/15"
                }`}
              >
                <Eye className="h-3 w-3" />
                {showSafeZones ? "Safe-Zone Grid On" : "2026 Safe Zones"}
              </button>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {(
                [
                  { id: "hero_only", label: "Hero Words Only", proOnly: false },
                  { id: "full_behind", label: "Full Behind", proOnly: true },
                  { id: "front_only", label: "Front Only", proOnly: false },
                ] as const
              ).map((m) => {
                const locked = m.proOnly && !isPro;
                const active = depthRenderMode === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    disabled={locked}
                    onClick={() => onChangeDepthRenderMode(m.id)}
                    className={`flex items-center justify-center gap-1 rounded-xl border px-2.5 py-2 text-[11px] font-semibold transition-all ${
                      active
                        ? "border-[#E54826] bg-[#E54826]/10 text-[#181715]"
                        : "border-[#181715]/10 bg-[#FCFBF8] text-[#5E5A53]"
                    } ${locked ? "opacity-55 cursor-not-allowed" : "hover:border-[#181715]/25"}`}
                  >
                    {locked && <Lock className="h-3 w-3 text-[#D97706]" />}
                    <span>{m.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 2. Hero Y-Offset & Scale Sliders */}
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl bg-[#FCFBF8] p-3 border border-[#181715]/10 space-y-1">
              <div className="flex justify-between text-[11px] font-semibold text-[#181715]">
                <span>2a. Hero Y-Offset</span>
                <span className="font-mono tabular-nums text-[#5E5A53]">
                  {heroYOffset > 0 ? `+${heroYOffset}` : heroYOffset}px
                </span>
              </div>
              <input
                type="range"
                min={-180}
                max={180}
                step={5}
                value={heroYOffset}
                onChange={(e) => onChangeHeroYOffset(Number(e.target.value))}
                className="w-full accent-[#E54826]"
              />
            </div>

            <div className="rounded-xl bg-[#FCFBF8] p-3 border border-[#181715]/10 space-y-1">
              <div className="flex justify-between text-[11px] font-semibold text-[#181715]">
                <span>2b. Hero Scale</span>
                <span className="font-mono tabular-nums text-[#5E5A53]">
                  {heroScale.toFixed(2)}x
                </span>
              </div>
              <input
                type="range"
                min={0.7}
                max={1.4}
                step={0.05}
                value={heroScale}
                onChange={(e) => onChangeHeroScale(Number(e.target.value))}
                className="w-full accent-[#E54826]"
              />
            </div>
          </div>

          {/* 3. Matte Edge Feather & Choke Sliders */}
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl bg-[#FCFBF8] p-3 border border-[#181715]/10 space-y-1">
              <div className="flex justify-between text-[11px] font-semibold text-[#181715]">
                <span>3a. Matte Edge Feather</span>
                <span className="font-mono tabular-nums text-[#5E5A53]">
                  {feather.toFixed(1)}px
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={10}
                step={0.5}
                value={feather}
                onChange={(e) => onChangeFeather(Number(e.target.value))}
                className="w-full accent-[#E54826]"
              />
            </div>

            <div className="rounded-xl bg-[#FCFBF8] p-3 border border-[#181715]/10 space-y-1">
              <div className="flex justify-between text-[11px] font-semibold text-[#181715]">
                <span>3b. Matte Edge Choke</span>
                <span className="font-mono tabular-nums text-[#5E5A53]">
                  {choke > 0 ? `+${choke}` : choke}px
                </span>
              </div>
              <input
                type="range"
                min={-8}
                max={8}
                step={1}
                value={choke}
                onChange={(e) => onChangeChoke(Number(e.target.value))}
                className="w-full accent-[#E54826]"
              />
            </div>
          </div>

          {/* 4. Saved Brand Kit Overrides */}
          <div className="rounded-xl bg-[#FCFBF8] p-3 border border-[#181715]/10 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="flex items-center gap-1.5 text-xs font-semibold text-[#181715]">
                <Bookmark className="h-3.5 w-3.5 text-[#E54826]" />
                4. Brand Kit Overrides
              </span>
              {brandKits.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  {brandKits.map((kit) => (
                    <div
                      key={kit.id}
                      className="inline-flex items-center gap-1 rounded-full bg-[#EAE5DC] px-2.5 py-0.5 text-[10px] font-semibold text-[#181715]"
                    >
                      <button
                        type="button"
                        onClick={() =>
                          onChangeBrandOverrides({
                            font_name: kit.overrides.font_name || brandOverrides.font_name,
                            primary_hex: kit.overrides.primary_hex || brandOverrides.primary_hex,
                            active_hex: kit.overrides.active_hex || brandOverrides.active_hex,
                            outline:
                              typeof kit.overrides.outline === "number"
                                ? kit.overrides.outline
                                : brandOverrides.outline,
                          })
                        }
                        className="hover:text-[#E54826]"
                      >
                        {kit.name}
                      </button>
                      <button
                        type="button"
                        onClick={() => void onDeleteBrandKit(kit.id)}
                        className="text-[#5E5A53] hover:text-[#E54826]"
                        aria-label={`Delete ${kit.name}`}
                      >
                        <Trash2 className="h-2.5 w-2.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="grid gap-2.5 sm:grid-cols-4">
              <div>
                <label className="mb-1 block text-[10px] font-mono uppercase text-[#5E5A53]">
                  Font
                </label>
                <select
                  value={
                    brandOverrides.custom_font_id
                      ? `custom:${brandOverrides.custom_font_id}`
                      : brandOverrides.font_name
                  }
                  onChange={(e) => {
                    const val = e.target.value;
                    if (val.startsWith("custom:")) {
                      const fid = val.slice(7);
                      const cf = customFonts.find((item) => item.id === fid);
                      onChangeBrandOverrides({
                        ...brandOverrides,
                        font_name: cf?.font_name || brandOverrides.font_name,
                        custom_font_id: fid,
                        custom_font_object_key: undefined,
                      });
                    } else {
                      onChangeBrandOverrides({
                        ...brandOverrides,
                        font_name: val,
                        custom_font_id: undefined,
                        custom_font_object_key: undefined,
                      });
                    }
                  }}
                  className="w-full min-h-[44px] sm:min-h-0 rounded-lg border border-[#181715]/15 bg-[#F5F2EB] px-2.5 py-2 sm:py-1.5 text-base sm:text-xs text-[#181715]"
                >
                  <optgroup label="Commercial-Safe Presets">
                    {BRAND_FONTS.map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </optgroup>
                  {customFonts.length > 0 && (
                    <optgroup label="Pro Custom Fonts">
                      {customFonts.map((cf) => (
                        <option key={cf.id} value={`custom:${cf.id}`}>
                          {cf.font_name} ({cf.ext})
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-[10px] font-mono uppercase text-[#5E5A53]">
                  Primary Hex
                </label>
                <div className="flex items-center gap-1.5">
                  <input
                    type="color"
                    value={brandOverrides.primary_hex}
                    onChange={(e) =>
                      onChangeBrandOverrides({ ...brandOverrides, primary_hex: e.target.value })
                    }
                    className="h-7 w-7 cursor-pointer rounded border border-[#181715]/15 bg-transparent"
                  />
                  <span className="font-mono text-[10px] text-[#5E5A53]">
                    {brandOverrides.primary_hex}
                  </span>
                </div>
              </div>

              <div>
                <label className="mb-1 block text-[10px] font-mono uppercase text-[#5E5A53]">
                  Power Word Hex
                </label>
                <div className="flex items-center gap-1.5">
                  <input
                    type="color"
                    value={brandOverrides.active_hex}
                    onChange={(e) =>
                      onChangeBrandOverrides({ ...brandOverrides, active_hex: e.target.value })
                    }
                    className="h-7 w-7 cursor-pointer rounded border border-[#181715]/15 bg-transparent"
                  />
                  <span className="font-mono text-[10px] text-[#5E5A53]">
                    {brandOverrides.active_hex}
                  </span>
                </div>
              </div>

              <div>
                <label className="mb-1 block text-[10px] font-mono uppercase text-[#5E5A53]">
                  Outline ({brandOverrides.outline}px)
                </label>
                <input
                  type="range"
                  min={0}
                  max={12}
                  step={1}
                  value={brandOverrides.outline}
                  onChange={(e) =>
                    onChangeBrandOverrides({
                      ...brandOverrides,
                      outline: Number(e.target.value),
                    })
                  }
                  className="w-full accent-[#E54826]"
                />
              </div>
            </div>

            {/* Pro Custom Font Upload (.ttf / .otf, max 5 MB) */}
            {onUploadCustomFont && (
              <div className="rounded-xl border border-[#181715]/10 bg-[#F5F2EB]/70 p-2.5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-[#5E5A53]">
                    {!isPro && <Lock className="h-3 w-3 text-[#D97706]" />}
                    Custom Fonts (.ttf / .otf · max 5 MB)
                  </span>
                  {isPro ? (
                    <label className="clay-pill cursor-pointer px-2.5 py-1 text-[10px] font-semibold text-[#181715]">
                      {uploadingFont ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Upload className="h-3 w-3 text-[#E54826]" />
                      )}
                      {uploadingFont ? "Uploading…" : "Upload Font"}
                      <input
                        type="file"
                        accept=".ttf,.otf"
                        disabled={uploadingFont || isExpired}
                        className="hidden"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          e.target.value = "";
                          if (!f) return;
                          setFontUploadError(null);
                          if (f.size > 5 * 1024 * 1024) {
                            setFontUploadError("Font file exceeds 5 MB limit.");
                            return;
                          }
                          setUploadingFont(true);
                          onUploadCustomFont(f)
                            .catch((err) => {
                              setFontUploadError(
                                err instanceof Error ? err.message : "Font upload failed"
                              );
                            })
                            .finally(() => setUploadingFont(false));
                        }}
                      />
                    </label>
                  ) : (
                    <span className="rounded-full bg-[#D97706]/15 px-2 py-0.5 font-mono text-[10px] font-bold text-[#D97706]">
                      Pro Plan Only
                    </span>
                  )}
                </div>
                {fontUploadError && (
                  <p className="text-[11px] font-medium text-[#E54826]">{fontUploadError}</p>
                )}
                {customFonts.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {customFonts.map((cf) => {
                      const active = brandOverrides.custom_font_id === cf.id;
                      return (
                        <div
                          key={cf.id}
                          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] ${
                            active
                              ? "border-[#E54826] bg-[#E54826]/10 text-[#181715]"
                              : "border-[#181715]/12 bg-[#FCFBF8] text-[#181715]"
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() =>
                              onChangeBrandOverrides({
                                ...brandOverrides,
                                font_name: cf.font_name,
                                custom_font_id: cf.id,
                                custom_font_object_key: undefined,
                              })
                            }
                            className="font-mono font-semibold"
                          >
                            {cf.font_name}
                          </button>
                          {onDeleteCustomFont && (
                            <button
                              type="button"
                              onClick={() => void onDeleteCustomFont(cf.id)}
                              className="text-[#5E5A53] hover:text-[#E54826]"
                              aria-label={`Delete ${cf.font_name}`}
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2 pt-1">
              <input
                type="text"
                value={kitName}
                onChange={(e) => setKitName(e.target.value)}
                placeholder="Save preset as Brand Kit name…"
                className="flex-1 min-h-[44px] sm:min-h-0 min-w-[160px] rounded-xl border border-[#181715]/15 bg-[#F5F2EB] px-3 py-2 sm:py-1.5 text-base sm:text-xs text-[#181715] outline-none focus:border-[#E54826]"
              />
              <button
                type="button"
                disabled={!kitName.trim() || savingKit}
                onClick={() => void handleSaveKitClick()}
                className="clay-button clay-button-paper min-h-[44px] sm:min-h-0 px-3 py-1.5 text-xs sm:text-[11px]"
              >
                {savingKit ? <Loader2 className="h-3 w-3 animate-spin" /> : "Save Kit"}
              </button>
            </div>
          </div>

          {/* 5. Click-to-Toggle Hero Beats */}
          <div className="space-y-2">
            <p className="text-xs font-semibold text-[#181715]">
              5. Click-to-Toggle Behind-Speaker Hero Beats
            </p>
            {beats.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {beats.map((b, idx) => (
                  <button
                    key={`${b.text}-${idx}`}
                    type="button"
                    onClick={() => onToggleExistingBeat(idx)}
                    title={
                      !b.promote_to_front
                        ? "Behind speaker (click to bring to front)"
                        : "In front of speaker (click to place behind speaker)"
                    }
                    style={{ color: !b.promote_to_front ? "#FEF08A" : "#3F3B36" }}
                    className={`min-h-[36px] select-none rounded-full px-3 py-1 font-mono text-[11px] font-semibold transition-colors ${
                      !b.promote_to_front
                        ? "border border-[#181715] bg-[#181715] text-[#FEF08A] shadow-sm"
                        : "border border-[#181715]/25 bg-[#FCFBF8] text-[#3F3B36] line-through"
                    }`}
                  >
                    {b.text} ({b.start_sec.toFixed(1)}s)
                  </button>
                ))}
              </div>
            )}
            <div className="flex max-h-24 flex-wrap gap-1 overflow-y-auto rounded-xl bg-[#FCFBF8] p-2.5 border border-[#181715]/10">
              {words.slice(0, 48).map((w) => {
                const selected = activeWordStarts.has(Math.round(w.start * 10));
                return (
                  <button
                    key={w.id}
                    type="button"
                    onClick={() => onToggleBeatWord(w)}
                    className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      selected
                        ? "bg-[#E54826] text-[#FCFBF8]"
                        : "bg-[#F5F2EB] text-[#181715] hover:bg-[#EAE5DC]"
                    }`}
                  >
                    {w.word}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex items-center justify-between pt-1">
            <span className="text-[11px] text-[#5E5A53]">
              {isDepthTemplate
                ? "Changes preview live above. Re-render burns final 1080p HD MP4."
                : "Select a Depth template above to activate behind-speaker compositing."}
            </span>
            <button
              type="button"
              disabled={rerendering || isExpired}
              onClick={() => void onRerenderHd()}
              className="clay-button clay-button-rec min-h-[44px] sm:min-h-0 px-4 py-2 text-xs"
            >
              {rerendering ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" />
              )}
              Re-Render HD Clip
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
