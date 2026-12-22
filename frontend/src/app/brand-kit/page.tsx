"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Bookmark,
  Check,
  CheckCircle2,
  Edit3,
  Loader2,
  Lock,
  Palette,
  Plus,
  Trash2,
  Type,
  Upload,
} from "lucide-react";
import {
  cloneCreatorStyle,
  createBrandKit,
  deleteBrandKit,
  deleteCustomFont,
  fetchProtectedAssetUrl,
  getTemplates,
  listBrandKits,
  listCustomFonts,
  listLooks,
  updateBrandKit,
  uploadCustomFont,
} from "@/lib/api";
import { useAuth } from "@/lib/supabase";
import { BrandKit, CaptionTemplateSpec, CustomFontItem, LookPresetSummary } from "@/types/manifest";

const BUILTIN_FONTS = [
  "Anton",
  "Montserrat",
  "Inter",
  "Bebas Neue",
  "Poppins",
  "Playfair Display",
  "DM Serif Display",
  "Noto Sans Devanagari",
];

const CASING_OPTIONS = [
  { value: "upper", label: "ALL CAPS" },
  { value: "sentence", label: "Sentence Case" },
  { value: "lower", label: "lowercase" },
  { value: "none", label: "As Spoken" },
] as const;

export default function BrandKitPage() {
  const router = useRouter();
  const { loading: authLoading, authenticated, billing } = useAuth();
  const planTier = (billing?.user?.plan_tier || "free").toLowerCase();
  const isFree = planTier === "free";
  const isPro = planTier === "pro";

  const [kits, setKits] = useState<BrandKit[]>([]);
  const [fonts, setFonts] = useState<CustomFontItem[]>([]);
  const [templates, setTemplates] = useState<CaptionTemplateSpec[]>([]);
  const [loading, setLoading] = useState(true);

  const [specimenText, setSpecimenText] = useState(
    "Wait for the punchline • कहानी पूरी होने दो"
  );
  const [activePreviewFont, setActivePreviewFont] = useState<string>("Anton");

  // Font upload state
  const [dragFontActive, setDragFontActive] = useState(false);
  const [uploadingFont, setUploadingFont] = useState(false);
  const [fontNameInput, setFontNameInput] = useState("");
  const [fontError, setFontError] = useState<string | null>(null);
  const fontInputRef = useRef<HTMLInputElement | null>(null);

  // Brand Kit form state
  const [editingKitId, setEditingKitId] = useState<string | null>(null);
  const [kitName, setKitName] = useState("");
  const [defaultTemplateId, setDefaultTemplateId] = useState("hormozi_punch");
  const [caseTransform, setCaseTransform] = useState<string>("upper");
  const [fontName, setFontName] = useState("Anton");
  const [customFontId, setCustomFontId] = useState<string>("");
  const [primaryHex, setPrimaryHex] = useState("#FFFFFF");
  const [activeHex, setActiveHex] = useState("#FFE600");
  const [outlinePx, setOutlinePx] = useState(4);
  const [savingKit, setSavingKit] = useState(false);
  const [kitError, setKitError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [cloneName, setCloneName] = useState("");
  const [cloneUrlsText, setCloneUrlsText] = useState("");
  const [cloningStyle, setCloningStyle] = useState(false);
  const [cloneError, setCloneError] = useState<string | null>(null);
  const [clonedLooks, setClonedLooks] = useState<LookPresetSummary[]>([]);

  useEffect(() => {
    if (!authLoading && !authenticated) {
      router.replace("/login");
    }
  }, [authLoading, authenticated, router]);

  const loadData = useCallback(async () => {
    if (!authenticated) return;
    setLoading(true);
    try {
      const [kitRows, fontRows, tplRows, lookRows] = await Promise.all([
        listBrandKits().catch(() => []),
        listCustomFonts().catch(() => []),
        getTemplates().catch(() => []),
        listLooks().catch(() => []),
      ]);
      setKits(kitRows);
      setFonts(fontRows);
      setTemplates(tplRows);
      setClonedLooks(lookRows.filter((l) => l.is_custom));
    } finally {
      setLoading(false);
    }
  }, [authenticated]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  // Register custom fonts in document.fonts so @font-face specimen renders immediately
  useEffect(() => {
    if (fonts.length === 0 || typeof window === "undefined") return;
    let cancelled = false;
    (async () => {
      for (const cf of fonts) {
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
          // Non-fatal browser preview fallback
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [fonts]);

  async function handleFontUpload(file: File | null) {
    if (!file) return;
    setFontError(null);
    setToast(null);
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".ttf") && !lower.endsWith(".otf")) {
      setFontError("Only .ttf and .otf font files are supported.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setFontError("Font file exceeds the 5 MB maximum upload cap.");
      return;
    }
    setUploadingFont(true);
    try {
      const uploaded = await uploadCustomFont(file, fontNameInput.trim() || undefined);
      setFonts((prev) => [uploaded, ...prev]);
      setFontNameInput("");
      setActivePreviewFont(uploaded.font_name);
      setFontName(uploaded.font_name);
      setCustomFontId(uploaded.id);
      setToast(`Uploaded "${uploaded.font_name}" (${uploaded.ext.toUpperCase()}).`);
    } catch (err) {
      setFontError(err instanceof Error ? err.message : "Failed to upload custom font");
    } finally {
      setUploadingFont(false);
    }
  }

  async function handleDeleteFont(fontId: string) {
    setFontError(null);
    setToast(null);
    try {
      await deleteCustomFont(fontId);
      setFonts((prev) => prev.filter((f) => f.id !== fontId));
      if (customFontId === fontId) {
        setCustomFontId("");
        setFontName("Anton");
      }
      setToast("Custom font deleted.");
    } catch (err) {
      setFontError(err instanceof Error ? err.message : "Could not delete font");
    }
  }

  function resetKitForm() {
    setEditingKitId(null);
    setKitName("");
    setDefaultTemplateId("hormozi_punch");
    setCaseTransform("upper");
    setFontName("Anton");
    setCustomFontId("");
    setPrimaryHex("#FFFFFF");
    setActiveHex("#FFE600");
    setOutlinePx(4);
    setKitError(null);
  }

  function startEditingKit(kit: BrandKit) {
    setEditingKitId(kit.id);
    setKitName(kit.name);
    const ov = kit.overrides || {};
    setDefaultTemplateId(
      typeof ov.template_id === "string" ? ov.template_id : "hormozi_punch"
    );
    setCaseTransform(
      typeof ov.case_transform === "string" ? ov.case_transform : "upper"
    );
    setFontName(typeof ov.font_name === "string" ? ov.font_name : "Anton");
    setCustomFontId(typeof ov.custom_font_id === "string" ? ov.custom_font_id : "");
    setPrimaryHex(typeof ov.primary_hex === "string" ? ov.primary_hex : "#FFFFFF");
    setActiveHex(typeof ov.active_hex === "string" ? ov.active_hex : "#FFE600");
    setOutlinePx(typeof ov.outline === "number" ? ov.outline : 4);
    setActivePreviewFont(typeof ov.font_name === "string" ? ov.font_name : "Anton");
    setKitError(null);
  }

  async function handleSaveKit(e: React.FormEvent) {
    e.preventDefault();
    if (!kitName.trim()) {
      setKitError("Enter a Brand Kit name.");
      return;
    }
    setKitError(null);
    setToast(null);
    setSavingKit(true);

    const overrides: BrandKit["overrides"] = {
      font_name: fontName,
      primary_hex: primaryHex,
      active_hex: activeHex,
      outline: outlinePx,
      template_id: defaultTemplateId,
      case_transform: caseTransform,
      ...(customFontId ? { custom_font_id: customFontId } : {}),
    };

    try {
      if (editingKitId) {
        const updated = await updateBrandKit(editingKitId, {
          name: kitName.trim(),
          overrides,
        });
        setKits((prev) => prev.map((k) => (k.id === updated.id ? updated : k)));
        setToast(`Updated Brand Kit "${updated.name}".`);
        resetKitForm();
      } else {
        const created = await createBrandKit(kitName.trim(), overrides);
        setKits((prev) => [created, ...prev]);
        setToast(`Saved Brand Kit "${created.name}".`);
        resetKitForm();
      }
    } catch (err) {
      setKitError(err instanceof Error ? err.message : "Could not save Brand Kit");
    } finally {
      setSavingKit(false);
    }
  }

  async function handleDeleteKit(id: string) {
    setKitError(null);
    setToast(null);
    try {
      await deleteBrandKit(id);
      setKits((prev) => prev.filter((k) => k.id !== id));
      if (editingKitId === id) resetKitForm();
      setToast("Brand Kit deleted.");
    } catch (err) {
      setKitError(err instanceof Error ? err.message : "Failed to delete Brand Kit");
    }
  }

  if (authLoading || loading) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center text-sm text-[#5E5A53]">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#E54826]" />
        Loading Brand Kit Studio…
      </div>
    );
  }

  const starterLimitReached = (planTier === "starter" || planTier === "creator") && kits.length >= 1 && !editingKitId;

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 sm:px-6 pt-6 sm:pt-8 pb-24 md:pb-16">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <Link
            href="/dashboard"
            className="inline-flex min-h-[44px] items-center gap-1.5 text-xs font-semibold text-[#5E5A53] hover:text-[#181715]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Studio
          </Link>
          <p className="font-mono text-xs uppercase tracking-wider text-[#E54826] font-semibold">
            Brand Kit &amp; Custom Fonts
          </p>
          <h1 className="mt-1 font-display text-2xl sm:text-3xl font-bold text-[#181715]">
            Consistent colors, templates &amp; custom typography
          </h1>
        </div>

        <div className="clay-well flex items-center gap-2.5 px-4 py-2 text-xs">
          <span className="text-[#5E5A53]">Current Tier:</span>
          <span className="rounded-full bg-[#181715] px-2.5 py-0.5 font-mono text-[11px] font-bold uppercase text-[#FCFBF8]">
            {planTier}
          </span>
        </div>
      </div>

      {toast && (
        <div className="flex items-center gap-2 rounded-2xl border border-[#168457]/30 bg-[#168457]/10 px-4 py-3 text-xs font-medium text-[#168457]">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{toast}</span>
        </div>
      )}

      {/* Non-Pro / Free Upgrade Banner */}
      {!isPro && (
        <div className="clay-card border-[#D97706]/30 p-5 sm:p-6 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1 max-w-2xl">
            <div className="inline-flex items-center gap-1.5 rounded-full bg-[#D97706]/15 px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase text-[#92400E]">
              <Lock className="h-3 w-3" />
              {isFree ? "Paid Pack Required for Brand Kits" : "Pro Plan Unlocks Custom Fonts & Unlimited Kits"}
            </div>
            <h2 className="font-display text-lg font-bold text-[#181715]">
              {isFree
                ? "Unlock saved Brand Kits & custom .ttf/.otf typography"
                : "Upgrade to Pro for custom .ttf/.otf uploads & unlimited Brand Kits"}
            </h2>
            <p className="text-xs leading-relaxed text-[#5E5A53]">
              {isFree
                ? "Starter & Creator packs include 1 saved Brand Kit and clean watermark-free HD exports. Pro unlocks unlimited Brand Kits and custom .ttf/.otf font uploads."
                : "Your current plan includes 1 saved Brand Kit. Upgrade to the Pro Pack to upload your own .ttf/.otf brand fonts and save unlimited client Brand Kits."}
            </p>
          </div>
          <Link
            href="/billing"
            className="clay-button clay-button-rec min-h-[44px] px-5 py-2.5 text-xs shrink-0"
          >
            Upgrade to Pro
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12 items-start">
        {/* LEFT COLUMN: Brand Kit Presets + Builder */}
        <section className="lg:col-span-7 space-y-6">
          {/* Saved Brand Kits */}
          <div className="clay-card p-5 sm:p-6 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Bookmark className="h-4 w-4 text-[#E54826]" />
                <h2 className="font-display text-lg font-bold text-[#181715]">
                  Saved Brand Kits ({kits.length})
                </h2>
              </div>
              {editingKitId && (
                <button
                  type="button"
                  onClick={resetKitForm}
                  className="clay-pill min-h-[44px] px-3 py-1.5 text-xs font-semibold text-[#5E5A53] hover:text-[#181715]"
                >
                  Cancel Edit
                </button>
              )}
            </div>

            {kits.length === 0 ? (
              <div className="clay-well p-6 text-center space-y-1.5">
                <p className="font-display text-sm font-bold text-[#181715]">
                  No Brand Kits saved yet
                </p>
                <p className="text-xs text-[#5E5A53]">
                  Create a Brand Kit preset below to apply your colors, casing, template, and font across jobs.
                </p>
              </div>
            ) : (
              <div className="grid gap-3 sm:grid-cols-2">
                {kits.map((kit) => {
                  const ov = kit.overrides || {};
                  const pHex = typeof ov.primary_hex === "string" ? ov.primary_hex : "#FFFFFF";
                  const aHex = typeof ov.active_hex === "string" ? ov.active_hex : "#FFE600";
                  const fName = typeof ov.font_name === "string" ? ov.font_name : "Anton";
                  const tplId = typeof ov.template_id === "string" ? ov.template_id : "hormozi_punch";
                  const casing = typeof ov.case_transform === "string" ? ov.case_transform : "upper";
                  return (
                    <div
                      key={kit.id}
                      className={`clay-well p-4 flex flex-col justify-between gap-3 ${
                        editingKitId === kit.id ? "ring-2 ring-[#E54826]" : ""
                      }`}
                    >
                      <div className="space-y-2.5">
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <h3 className="truncate font-display text-sm font-bold text-[#181715]">
                              {kit.name}
                            </h3>
                            <p className="font-mono text-[11px] text-[#5E5A53] truncate">
                              {fName} • {tplId}
                            </p>
                          </div>
                          <div className="flex items-center gap-1 shrink-0">
                            <span
                              className="h-5 w-5 rounded-full border border-[#181715]/20"
                              style={{ backgroundColor: pHex }}
                              title={`Primary ${pHex}`}
                            />
                            <span
                              className="h-5 w-5 rounded-full border border-[#181715]/20"
                              style={{ backgroundColor: aHex }}
                              title={`Highlight ${aHex}`}
                            />
                          </div>
                        </div>

                        {/* Dark stage preview chip */}
                        <div
                          className="rounded-xl bg-[#171614] px-3 py-2 text-center text-sm font-extrabold"
                          style={{ fontFamily: `"${fName}", var(--font-display), sans-serif` }}
                        >
                          <span style={{ color: pHex }}>
                            {casing === "upper" ? "HOOK " : casing === "lower" ? "hook " : "Hook "}
                          </span>
                          <span style={{ color: aHex }}>
                            {casing === "upper" ? "PAYOFF" : casing === "lower" ? "payoff" : "Payoff"}
                          </span>
                        </div>
                      </div>

                      <div className="flex items-center justify-between gap-2 pt-1">
                        <span className="rounded-full bg-[#FCFBF8] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#5E5A53]">
                          {casing.toUpperCase()} • {typeof ov.outline === "number" ? ov.outline : 4}px
                        </span>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => startEditingKit(kit)}
                            className="clay-pill min-h-[44px] min-w-[44px] justify-center px-2.5 text-xs font-semibold text-[#181715] hover:bg-[#FCFBF8]"
                            aria-label={`Edit ${kit.name}`}
                          >
                            <Edit3 className="h-3.5 w-3.5" />
                            <span>Edit</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleDeleteKit(kit.id)}
                            className="clay-pill min-h-[44px] min-w-[44px] justify-center px-2.5 text-xs font-semibold text-[#E54826] hover:bg-[#E54826]/10"
                            aria-label={`Delete ${kit.name}`}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Create / Edit Brand Kit Form */}
          <form onSubmit={handleSaveKit} className="clay-card p-5 sm:p-6 space-y-4">
            <div className="flex items-center gap-2">
              <Palette className="h-4 w-4 text-[#E54826]" />
              <h2 className="font-display text-lg font-bold text-[#181715]">
                {editingKitId ? "Update Brand Kit Preset" : "Create Brand Kit Preset"}
              </h2>
            </div>

            {kitError && (
              <div className="flex items-center gap-2 rounded-xl border border-[#E54826]/30 bg-[#E54826]/10 px-3.5 py-2.5 text-xs font-medium text-[#E54826]">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{kitError}</span>
              </div>
            )}

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label
                  htmlFor="bk-name"
                  className="mb-1.5 block text-xs font-semibold text-[#181715]"
                >
                  Brand Kit Name
                </label>
                <input
                  id="bk-name"
                  type="text"
                  required
                  maxLength={100}
                  value={kitName}
                  onChange={(e) => setKitName(e.target.value)}
                  placeholder="e.g. Hindi Finance Channel"
                  className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2.5 text-base sm:text-sm text-[#181715] outline-none focus:border-[#E54826]"
                />
              </div>

              <div>
                <label
                  htmlFor="bk-template"
                  className="mb-1.5 block text-xs font-semibold text-[#181715]"
                >
                  Default Caption Template
                </label>
                <select
                  id="bk-template"
                  value={defaultTemplateId}
                  onChange={(e) => setDefaultTemplateId(e.target.value)}
                  className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 text-base sm:text-xs text-[#181715]"
                >
                  {(templates.length > 0
                    ? templates
                    : [
                        { template_id: "hormozi_punch", name: "Hormozi Punch" },
                        { template_id: "hormozi_box", name: "Hormozi Box" },
                        { template_id: "ali_clean", name: "Ali Clean" },
                        { template_id: "iman_editorial", name: "Iman Editorial" },
                        { template_id: "shamani_serif", name: "Shamani Serif" },
                        { template_id: "desi_podcast_pill", name: "Desi Podcast Pill" },
                        { template_id: "eclipse_depth", name: "Eclipse Depth" },
                        { template_id: "monument_kumar_depth", name: "Monument / Kumar Depth" },
                      ]
                  ).map((tpl) => (
                    <option key={tpl.template_id} value={tpl.template_id}>
                      {tpl.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="bk-casing"
                  className="mb-1.5 block text-xs font-semibold text-[#181715]"
                >
                  Caption Casing
                </label>
                <select
                  id="bk-casing"
                  value={caseTransform}
                  onChange={(e) => setCaseTransform(e.target.value)}
                  className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 text-base sm:text-xs text-[#181715]"
                >
                  {CASING_OPTIONS.map((c) => (
                    <option key={c.value} value={c.value}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="bk-font"
                  className="mb-1.5 block text-xs font-semibold text-[#181715]"
                >
                  Caption Font
                </label>
                <select
                  id="bk-font"
                  value={customFontId ? `custom:${customFontId}` : fontName}
                  onChange={(e) => {
                    const val = e.target.value;
                    if (val.startsWith("custom:")) {
                      const fid = val.slice(7);
                      const cf = fonts.find((item) => item.id === fid);
                      setCustomFontId(fid);
                      setFontName(cf?.font_name || fontName);
                      if (cf?.font_name) setActivePreviewFont(cf.font_name);
                    } else {
                      setCustomFontId("");
                      setFontName(val);
                      setActivePreviewFont(val);
                    }
                  }}
                  className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 text-base sm:text-xs text-[#181715]"
                >
                  <optgroup label="Built-In Studio Fonts">
                    {BUILTIN_FONTS.map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </optgroup>
                  {fonts.length > 0 && (
                    <optgroup label="Uploaded Pro Fonts">
                      {fonts.map((cf) => (
                        <option key={cf.id} value={`custom:${cf.id}`}>
                          {cf.font_name} (.{cf.ext})
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              </div>

              <div>
                <label
                  htmlFor="bk-outline"
                  className="mb-1.5 flex items-center justify-between text-xs font-semibold text-[#181715]"
                >
                  <span>Stroke Outline</span>
                  <span className="font-mono text-[#5E5A53]">{outlinePx}px</span>
                </label>
                <input
                  id="bk-outline"
                  type="range"
                  min={0}
                  max={12}
                  step={1}
                  value={outlinePx}
                  onChange={(e) => setOutlinePx(Number(e.target.value))}
                  className="w-full min-h-[44px] accent-[#E54826]"
                />
              </div>

              <div>
                <label
                  htmlFor="bk-primary-color"
                  className="mb-1.5 block text-xs font-semibold text-[#181715]"
                >
                  Primary Text Color
                </label>
                <div className="flex items-center gap-2.5 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 min-h-[44px]">
                  <input
                    id="bk-primary-color"
                    type="color"
                    value={primaryHex}
                    onChange={(e) => setPrimaryHex(e.target.value)}
                    className="h-7 w-9 cursor-pointer rounded border border-[#181715]/15 bg-transparent"
                  />
                  <span className="font-mono text-xs text-[#181715]">{primaryHex}</span>
                </div>
              </div>

              <div>
                <label
                  htmlFor="bk-active-color"
                  className="mb-1.5 block text-xs font-semibold text-[#181715]"
                >
                  Power Word / Highlight Color
                </label>
                <div className="flex items-center gap-2.5 rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3 py-2 min-h-[44px]">
                  <input
                    id="bk-active-color"
                    type="color"
                    value={activeHex}
                    onChange={(e) => setActiveHex(e.target.value)}
                    className="h-7 w-9 cursor-pointer rounded border border-[#181715]/15 bg-transparent"
                  />
                  <span className="font-mono text-xs text-[#181715]">{activeHex}</span>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
              <p className="text-[11px] text-[#5E5A53]">
                {isFree
                  ? "Requires Starter, Creator, or Pro to save presets."
                  : starterLimitReached
                  ? "Starter/Creator allows 1 kit. Edit your existing kit or upgrade to Pro."
                  : "Attach any saved Brand Kit inside the Dashboard composer."}
              </p>
              <button
                type="submit"
                disabled={savingKit || isFree || starterLimitReached}
                className="clay-button clay-button-rec min-h-[44px] px-5 py-2.5 text-xs"
              >
                {savingKit ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : editingKitId ? (
                  <Check className="h-3.5 w-3.5" />
                ) : (
                  <Plus className="h-3.5 w-3.5" />
                )}
                {editingKitId ? "Save Changes" : "Save Brand Kit"}
              </button>
            </div>
          </form>
        </section>

        {/* RIGHT COLUMN: Pro Custom Font Manager & Live @font-face Specimen */}
        <section className="lg:col-span-5 space-y-6">
          {/* Live @font-face Specimen Preview */}
          <div className="clay-card p-5 sm:p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Type className="h-4 w-4 text-[#E54826]" />
                <h2 className="font-display text-lg font-bold text-[#181715]">
                  Live Font Specimen
                </h2>
              </div>
              <span className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#181715]">
                {activePreviewFont}
              </span>
            </div>

            <div>
              <label
                htmlFor="specimen-input"
                className="mb-1.5 block text-xs font-semibold text-[#181715]"
              >
                Type English or Hindi/Devanagari sample text
              </label>
              <input
                id="specimen-input"
                type="text"
                value={specimenText}
                onChange={(e) => setSpecimenText(e.target.value)}
                placeholder="Type any headline or caption line…"
                className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2.5 text-base sm:text-sm text-[#181715] outline-none focus:border-[#E54826]"
              />
            </div>

            <div className="rounded-2xl bg-[#171614] p-5 text-center border border-[#181715]/20 min-h-[120px] flex flex-col items-center justify-center gap-2">
              <p
                className="text-2xl sm:text-3xl font-extrabold leading-snug break-words max-w-full"
                style={{
                  fontFamily: `"${activePreviewFont}", var(--font-devanagari), var(--font-display), sans-serif`,
                  color: primaryHex,
                  textShadow:
                    outlinePx > 0
                      ? `0 2px 0 #000, -1px -1px 0 #000, 1px -1px 0 #000`
                      : "none",
                }}
              >
                {caseTransform === "upper"
                  ? specimenText.toUpperCase()
                  : caseTransform === "lower"
                    ? specimenText.toLowerCase()
                    : specimenText}
              </p>
              <span
                className="font-mono text-xs font-bold"
                style={{ color: activeHex }}
              >
                Power Word Highlight Preview
              </span>
            </div>
          </div>

          {/* Pro Custom .ttf / .otf Font Uploader */}
          <div className="clay-card p-5 sm:p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="font-display text-lg font-bold text-[#181715]">
                  Custom Fonts (.ttf / .otf)
                </h2>
                <p className="text-xs text-[#5E5A53]">
                  Max 5 MB per font • Burned via HarfBuzz/libass
                </p>
              </div>
              {!isPro && (
                <span className="inline-flex items-center gap-1 rounded-full bg-[#D97706]/15 px-2.5 py-1 font-mono text-[10px] font-bold uppercase text-[#92400E]">
                  <Lock className="h-3 w-3" /> Pro Only
                </span>
              )}
            </div>

            {fontError && (
              <div className="flex items-center gap-2 rounded-xl border border-[#E54826]/30 bg-[#E54826]/10 px-3.5 py-2.5 text-xs font-medium text-[#E54826]">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{fontError}</span>
              </div>
            )}

            <div>
              <label
                htmlFor="custom-font-name"
                className="mb-1.5 block text-xs font-semibold text-[#181715]"
              >
                Display Family Name (optional)
              </label>
              <input
                id="custom-font-name"
                type="text"
                maxLength={80}
                disabled={!isPro || uploadingFont}
                value={fontNameInput}
                onChange={(e) => setFontNameInput(e.target.value)}
                placeholder="Auto-detected from SFNT header if blank"
                className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2.5 text-base sm:text-sm text-[#181715] outline-none focus:border-[#E54826] disabled:opacity-60"
              />
            </div>

            <div
              onDragOver={(e) => {
                if (!isPro) return;
                e.preventDefault();
                setDragFontActive(true);
              }}
              onDragLeave={() => setDragFontActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragFontActive(false);
                if (!isPro) return;
                const f = e.dataTransfer.files?.[0] ?? null;
                void handleFontUpload(f);
              }}
              onClick={() => {
                if (isPro && !uploadingFont) fontInputRef.current?.click();
              }}
              className={`rounded-2xl border-2 border-dashed p-6 text-center transition-colors ${
                !isPro
                  ? "cursor-not-allowed border-[#181715]/10 bg-[#EAE5DC]/60 opacity-75"
                  : dragFontActive
                    ? "cursor-pointer border-[#E54826] bg-[#E54826]/8"
                    : "cursor-pointer border-[#181715]/18 bg-[#F5F2EB]/65 hover:border-[#E54826]/60"
              }`}
            >
              <input
                ref={fontInputRef}
                type="file"
                accept=".ttf,.otf"
                disabled={!isPro || uploadingFont}
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0] ?? null;
                  e.target.value = "";
                  void handleFontUpload(f);
                }}
              />
              {uploadingFont ? (
                <Loader2 className="mx-auto h-7 w-7 animate-spin text-[#E54826]" />
              ) : (
                <Upload className="mx-auto h-7 w-7 text-[#E54826]" />
              )}
              <p className="mt-2 font-display text-sm font-bold text-[#181715]">
                {uploadingFont
                  ? "Uploading font…"
                  : isPro
                    ? "Drop .ttf / .otf here or tap to browse"
                    : "Upgrade to Pro to upload custom fonts"}
              </p>
              <p className="mt-0.5 text-[11px] text-[#5E5A53]">
                Validated by SFNT TrueType/OpenType magic bytes
              </p>
            </div>

            {/* Uploaded Fonts List */}
            <div className="space-y-2">
              <p className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#5E5A53]">
                Your Uploaded Fonts ({fonts.length})
              </p>
              {fonts.length === 0 ? (
                <p className="rounded-xl bg-[#EAE5DC]/60 px-3.5 py-3 text-xs text-[#5E5A53]">
                  No custom fonts uploaded yet.
                </p>
              ) : (
                <ul className="space-y-2">
                  {fonts.map((cf) => {
                    const isPreviewing = activePreviewFont === cf.font_name;
                    return (
                      <li
                        key={cf.id}
                        className={`flex items-center justify-between gap-2 rounded-xl border px-3 py-2 ${
                          isPreviewing
                            ? "border-[#E54826] bg-[#E54826]/8"
                            : "border-[#181715]/10 bg-[#FCFBF8]"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            setActivePreviewFont(cf.font_name);
                            setFontName(cf.font_name);
                            setCustomFontId(cf.id);
                          }}
                          className="min-w-0 flex-1 text-left min-h-[44px] flex flex-col justify-center"
                        >
                          <span
                            className="truncate text-sm font-bold text-[#181715]"
                            style={{ fontFamily: `"${cf.font_name}", sans-serif` }}
                          >
                            {cf.font_name}
                          </span>
                          <span className="font-mono text-[10px] text-[#5E5A53] truncate">
                            {cf.original_filename} • {(cf.file_size_bytes / 1024).toFixed(1)} KB
                          </span>
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDeleteFont(cf.id)}
                          aria-label={`Delete ${cf.font_name}`}
                          className="clay-pill min-h-[44px] min-w-[44px] justify-center text-[#E54826] hover:bg-[#E54826]/10"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          </div>
        </section>

        {/* Clone a Creator Style DNA Extractor */}
        <section className="clay-card p-5 sm:p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-lg font-bold text-[#181715]">
                Clone a Creator Style
              </h2>
              <p className="text-xs text-[#5E5A53]">
                Extract editing DNA (cut pacing, typography, color &amp; motion density) from 1–5 public reference videos. Reference clips are analyzed in memory and never stored.
              </p>
            </div>
            <span className="rounded-full bg-[#168457]/12 px-3 py-1 font-mono text-[10px] font-semibold text-[#168457]">
              Style DNA Extractor
            </span>
          </div>

          {cloneError && (
            <div className="flex items-center gap-2 rounded-xl border border-[#E54826]/30 bg-[#E54826]/10 px-3.5 py-2.5 text-xs font-medium text-[#E54826]">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{cloneError}</span>
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2">
            <input
              type="text"
              value={cloneName}
              onChange={(e) => setCloneName(e.target.value)}
              maxLength={80}
              placeholder="Style name (e.g. Iman Kinetic Editorial)…"
              className="w-full min-h-[44px] rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2 text-base sm:text-xs text-[#181715]"
            />
            <button
              type="button"
              disabled={cloningStyle || !cloneName.trim() || !cloneUrlsText.trim()}
              onClick={() => {
                const refs = cloneUrlsText
                  .split(/[\n,]+/)
                  .map((s) => s.trim())
                  .filter(Boolean)
                  .slice(0, 5);
                if (!refs.length) return;
                setCloningStyle(true);
                setCloneError(null);
                void cloneCreatorStyle(cloneName.trim(), refs)
                  .then(() => {
                    setCloneName("");
                    setCloneUrlsText("");
                    setToast("Cloned creator Style DNA saved to dashboard Look Carousel.");
                    return loadData();
                  })
                  .catch((err) => {
                    setCloneError(err instanceof Error ? err.message : "Failed to clone creator style");
                  })
                  .finally(() => setCloningStyle(false));
              }}
              className="clay-button clay-button-rec min-h-[44px] px-4 py-2 text-xs justify-center"
            >
              {cloningStyle ? <Loader2 className="h-4 w-4 animate-spin" /> : <Plus className="h-4 w-4" />}
              <span>{cloningStyle ? "Extracting Style DNA…" : "Extract & Save Style"}</span>
            </button>
          </div>
          <textarea
            rows={2}
            value={cloneUrlsText}
            onChange={(e) => setCloneUrlsText(e.target.value)}
            placeholder="Paste 1–5 public MP4 URLs (one per line)…"
            className="w-full rounded-xl border border-[#181715]/15 bg-[#FCFBF8] px-3.5 py-2 text-base sm:text-xs text-[#181715]"
          />

          {clonedLooks.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {clonedLooks.map((cl) => (
                <span
                  key={cl.preset_id}
                  className="inline-flex items-center gap-2 rounded-full border border-[#181715]/12 bg-[#FCFBF8] px-3 py-1 text-xs font-semibold text-[#181715]"
                >
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: cl.accent_hex }} />
                  {cl.display_name}
                </span>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
