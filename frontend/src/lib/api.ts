import {
  AiThumbnailResponse,
  ApprovalRow,
  AutopilotConfig,
  AutopilotScanResult,
  BillingBalanceResponse,
  BillingMeResponse,
  BrandKit,
  CaptionPreset,
  CaptionScript,
  CaptionTemplateSpec,
  CheckoutResponse,
  CleanupResult,
  ClipManifest,
  ClipSummary,
  CreditPack,
  CreditTransaction,
  CustomFontItem,
  CustomLookItem,
  DepthMode,
  DepthPreviewFrameResponse,
  DiscoveredVideo,
  EstimateResponse,
  JobRecord,
  LookPresetSummary,
  MockCompleteResponse,
  MusicBedType,
  NleKitResponse,
  NleKitStatusResponse,
  PacingMode,
  PresignedUploadResponse,
  STTMode,
  SignedUrlsResponse,
  SystemHealth,
  TemplateMode,
  TextLayoutConfig,
  TrendingTop5Status,
  WatchedChannel,
} from "@/types/manifest";

const ENV_API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE ||
  process.env.NEXT_PUBLIC_API_URL ||
  ""
).trim().replace(/\/$/, "");

export const API_BASE = ENV_API_BASE || "http://localhost:8000";

function isLocalOrLanHost(hostname: string): boolean {
  const h = (hostname || "").toLowerCase();
  if (!h || h === "localhost" || h === "127.0.0.1") return true;
  if (/^(192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)$/.test(h)) {
    return true;
  }
  return false;
}

export function isWorkerConfigured(): boolean {
  if (ENV_API_BASE) return true;
  if (typeof window !== "undefined" && window.location?.hostname) {
    return isLocalOrLanHost(window.location.hostname);
  }
  return false;
}

export function getApiBase(): string {
  if (ENV_API_BASE) {
    return ENV_API_BASE;
  }
  if (typeof window !== "undefined" && window.location?.hostname) {
    if (isLocalOrLanHost(window.location.hostname)) {
      return `${window.location.protocol}//${window.location.hostname}:8000`;
    }
    return "";
  }
  return API_BASE;
}

const DEV_BYPASS = process.env.NEXT_PUBLIC_DEV_AUTH_BYPASS === "true";

let _tokenProvider: (() => Promise<string | null>) | null = null;
let _onUnauthorized: (() => void) | null = null;

export function setAuthTokenProvider(provider: (() => Promise<string | null>) | null) {
  _tokenProvider = provider;
}

export function setOnUnauthorizedHandler(handler: (() => void) | null) {
  _onUnauthorized = handler;
}

export class ApiError extends Error {
  status: number;
  detail: string;
  code: string;
  isInsufficientCredits: boolean;
  isTooLarge: boolean;
  isNotFound: boolean;
  isExpired: boolean;

  constructor(status: number, detail: string, code = "") {
    super(detail);
    this.status = status;
    this.detail = detail;
    this.code = code;
    this.isInsufficientCredits = status === 402;
    this.isTooLarge = status === 413;
    this.isNotFound = status === 404;
    this.isExpired = status === 410;
  }
}

async function authHeaders(extra?: Record<string, string>): Promise<Record<string, string>> {
  const headers: Record<string, string> = { ...(extra || {}) };
  if (_tokenProvider) {
    try {
      const token = await _tokenProvider();
      if (token) {
        headers["Authorization"] = `Bearer ${token}`;
      }
    } catch {
      // Ignore token lookup errors; backend handles 401 cleanly
    }
  }
  return headers;
}

async function parseErrorPayload(res: Response): Promise<{ detail: string; code: string }> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return { detail: data.detail, code: "" };
    if (data?.detail && typeof data.detail === "object" && !Array.isArray(data.detail)) {
      return {
        detail: String(data.detail.message || data.detail.detail || JSON.stringify(data.detail)),
        code: String(data.detail.code || ""),
      };
    }
    if (Array.isArray(data?.detail)) {
      return {
        detail: data.detail.map((d: { msg?: string }) => d?.msg || JSON.stringify(d)).join("; "),
        code: "",
      };
    }
    return { detail: JSON.stringify(data), code: "" };
  } catch {
    return { detail: (await res.text()) || `HTTP ${res.status}`, code: "" };
  }
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const base = getApiBase();
  if (!base) {
    throw new ApiError(
      503,
      "Video processing worker is not connected yet. Set NEXT_PUBLIC_API_BASE in Amplify to your Modal or FastAPI backend URL and redeploy.",
      "WORKER_UNCONFIGURED"
    );
  }
  const headers = await authHeaders(
    init.headers instanceof Headers
      ? Object.fromEntries(init.headers.entries())
      : (init.headers as Record<string, string> | undefined)
  );
  let res: Response;
  try {
    res = await fetch(`${base}${path}`, {
      ...init,
      headers,
    });
  } catch (err) {
    const raw = err instanceof Error ? err.message : "Network error";
    throw new ApiError(
      503,
      `Cannot reach Clipu video processing worker at ${base} (${raw}). Ensure the FastAPI/Modal backend is running and allows this origin via CORS.`,
      "WORKER_UNREACHABLE"
    );
  }
  if (!res.ok) {
    const parsed = await parseErrorPayload(res);
    if (res.status === 401 && !DEV_BYPASS && _onUnauthorized) {
      _onUnauthorized();
    }
    throw new ApiError(res.status, parsed.detail, parsed.code);
  }
  if (res.status === 204) {
    return undefined as unknown as T;
  }
  return res.json() as Promise<T>;
}

export interface YouTubePreviewMeta {
  ok: boolean;
  video_id: string;
  title: string;
  author_name: string;
  thumbnail_url: string;
}

export async function probeYouTubeMetadata(url: string): Promise<YouTubePreviewMeta | null> {
  try {
    const res = await fetch(`/api/youtube-preview?url=${encodeURIComponent(url)}`);
    if (!res.ok) return null;
    const data = (await res.json()) as YouTubePreviewMeta;
    return data?.ok ? data : null;
  } catch {
    return null;
  }
}

export function mediaUrl(path?: string | null): string {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("blob:")) {
    return path;
  }
  return `${getApiBase()}${path.startsWith("/") ? path : `/${path}`}`;
}

export interface CreateJobOptions {
  target_clips: number;
  max_duration_sec: number;
  pacing_mode: PacingMode;
  stt_mode: STTMode;
  caption_preset: CaptionPreset;
  template_id?: string;
  template_mode?: TemplateMode;
  preferred_template_ids?: string[];
  template_overrides?: Record<string, unknown>;
  brand_kit_id?: string;
  depth_mode?: DepthMode;
  include_nle_kit?: boolean;
  caption_script: CaptionScript;
  show_hook_banner: boolean;
  enable_hook_reordering: boolean;
  enable_silence_trimming: boolean;
  enable_audio_polish?: boolean;
  enable_dereverb?: boolean;
  enable_jumpcuts?: boolean;
  enable_dynamic_zooms?: boolean;
  enable_sfx?: boolean;
  music_bed?: MusicBedType;
  enable_broll?: boolean;
  custom_prompt?: string;
  generate_episode_pack?: boolean;
  r2_object_key?: string;
  original_filename?: string;
  look_preset?: string;
  look_accent_color?: string;
  look_subformat?: string;
  output_aspect?: "9:16" | "1:1" | "16:9";
  full_clip?: boolean;
  enable_hook_swap?: boolean;
  script_topic?: string;
  script_text?: string;
}

// --- Auth & Billing ---

export async function getAuthMe(): Promise<BillingMeResponse> {
  return apiFetch<BillingMeResponse>("/api/auth/me", { cache: "no-store" });
}

export async function getBillingMe(): Promise<BillingMeResponse> {
  return apiFetch<BillingMeResponse>("/api/billing/me", { cache: "no-store" });
}

export async function getBillingBalance(): Promise<BillingBalanceResponse> {
  return apiFetch<BillingBalanceResponse>("/api/billing/balance", { cache: "no-store" });
}

export async function getBillingPlans(): Promise<CreditPack[]> {
  return apiFetch<CreditPack[]>("/api/billing/plans", { cache: "no-store" });
}

export async function getCreditPacks(): Promise<CreditPack[]> {
  return getBillingPlans();
}

export async function getBillingLedger(limit = 50): Promise<CreditTransaction[]> {
  return apiFetch<CreditTransaction[]>(`/api/billing/ledger?limit=${limit}`, { cache: "no-store" });
}

export async function createBillingCheckout(
  pack_code: string,
  return_url: string
): Promise<CheckoutResponse> {
  return apiFetch<CheckoutResponse>("/api/billing/checkout", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pack_code, return_url }),
  });
}

export async function completeMockCheckout(order_id: string): Promise<MockCompleteResponse> {
  return apiFetch<MockCompleteResponse>("/api/billing/mock/complete", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ order_id }),
  });
}

// --- Estimates & Jobs ---

export async function estimateUrlJob(
  url: string,
  opts?: {
    template_id?: string;
    template_mode?: TemplateMode;
    preferred_template_ids?: string[];
    depth_mode?: DepthMode;
    include_nle_kit?: boolean;
  }
): Promise<EstimateResponse> {
  return apiFetch<EstimateResponse>("/api/jobs/estimate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url,
      youtube_url: url,
      template_id: opts?.template_id,
      template_mode: opts?.template_mode,
      preferred_template_ids: opts?.preferred_template_ids,
      depth_mode: opts?.depth_mode || "selective_burst",
      include_nle_kit: Boolean(opts?.include_nle_kit),
    }),
  });
}

export async function estimateFileJob(
  file: File,
  opts?: {
    template_id?: string;
    template_mode?: TemplateMode;
    preferred_template_ids?: string[];
    depth_mode?: DepthMode;
    include_nle_kit?: boolean;
  }
): Promise<EstimateResponse> {
  const form = new FormData();
  form.append("file", file);
  if (opts?.template_id) form.append("template_id", opts.template_id);
  if (opts?.template_mode) form.append("template_mode", opts.template_mode);
  if (opts?.preferred_template_ids && opts.preferred_template_ids.length > 0) {
    form.append("preferred_template_ids", JSON.stringify(opts.preferred_template_ids));
  }
  if (opts?.depth_mode) form.append("depth_mode", opts.depth_mode);
  if (opts?.include_nle_kit !== undefined) form.append("include_nle_kit", String(opts.include_nle_kit));
  return apiFetch<EstimateResponse>("/api/jobs/estimate", {
    method: "POST",
    body: form,
  });
}

export async function previewDepthSingleFrame(params: {
  file?: File | null;
  url?: string;
  template_id?: string;
  hero_text?: string;
  timestamp_sec?: number;
}): Promise<DepthPreviewFrameResponse> {
  if (params.file) {
    const form = new FormData();
    form.append("file", params.file);
    form.append("template_id", params.template_id || "eclipse_depth");
    form.append("hero_text", params.hero_text || "8 MONTHS");
    form.append("timestamp_sec", String(params.timestamp_sec ?? 2.0));
    return apiFetch<DepthPreviewFrameResponse>("/api/jobs/depth-preview-frame", {
      method: "POST",
      body: form,
    });
  }
  return apiFetch<DepthPreviewFrameResponse>("/api/jobs/depth-preview-frame", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url: params.url || "",
      template_id: params.template_id || "eclipse_depth",
      hero_text: params.hero_text || "8 MONTHS",
      timestamp_sec: params.timestamp_sec ?? 2.0,
    }),
  });
}

export async function createUrlJob(
  url: string,
  opts: CreateJobOptions
): Promise<JobRecord> {
  return apiFetch<JobRecord>("/api/jobs/url", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url: opts.r2_object_key ? undefined : url,
      ...opts,
    }),
  });
}

export async function createR2UploadJob(
  r2_object_key: string,
  original_filename: string,
  opts: CreateJobOptions
): Promise<JobRecord> {
  return apiFetch<JobRecord>("/api/jobs/url", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...opts,
      r2_object_key,
      original_filename,
    }),
  });
}

export async function presignR2Upload(
  filename: string,
  contentType: string,
  fileSizeBytes: number
): Promise<PresignedUploadResponse> {
  return apiFetch<PresignedUploadResponse>("/api/uploads/presign", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename,
      content_type: contentType || "video/mp4",
      file_size_bytes: fileSizeBytes,
    }),
  });
}

export async function uploadFileViaPresignedR2(
  file: File,
  onProgress?: (pct: number) => void
): Promise<{ object_key: string; usedR2: boolean }> {
  let presign: PresignedUploadResponse;
  try {
    presign = await presignR2Upload(
      file.name,
      file.type || "video/mp4",
      file.size
    );
  } catch (err) {
    if (err instanceof ApiError && (err.status === 400 || err.status === 404)) {
      return { object_key: "", usedR2: false };
    }
    throw err;
  }

  await new Promise<void>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open(presign.method || "PUT", presign.upload_url, true);
    if (presign.headers) {
      for (const [k, v] of Object.entries(presign.headers)) {
        xhr.setRequestHeader(k, v);
      }
    }
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve();
      } else {
        reject(new ApiError(xhr.status, `Direct R2 upload failed (${xhr.status})`));
      }
    };
    xhr.onerror = () => reject(new Error("Network error uploading file to storage"));
    xhr.send(file);
  });

  return { object_key: presign.object_key, usedR2: true };
}

export async function uploadVideoJob(
  file: File,
  opts: CreateJobOptions,
  onProgress?: (pct: number) => void
): Promise<JobRecord> {
  const token = _tokenProvider ? await _tokenProvider().catch(() => null) : null;
  const form = new FormData();
  form.append("file", file);
  form.append("target_clips", String(opts.target_clips));
  form.append("max_duration_sec", String(opts.max_duration_sec));
  form.append("pacing_mode", opts.pacing_mode);
  form.append("stt_mode", opts.stt_mode);
  form.append("caption_preset", opts.caption_preset);
  if (opts.template_id) {
    form.append("template_id", opts.template_id);
  }
  if (opts.template_mode) {
    form.append("template_mode", opts.template_mode);
  }
  if (opts.preferred_template_ids && opts.preferred_template_ids.length > 0) {
    form.append("preferred_template_ids", JSON.stringify(opts.preferred_template_ids));
  }
  if (opts.brand_kit_id) {
    form.append("brand_kit_id", opts.brand_kit_id);
  }
  if (opts.template_overrides && Object.keys(opts.template_overrides).length > 0) {
    form.append("template_overrides_json", JSON.stringify(opts.template_overrides));
  }
  if (opts.depth_mode) {
    form.append("depth_mode", opts.depth_mode);
  }
  if (opts.include_nle_kit !== undefined) {
    form.append("include_nle_kit", String(opts.include_nle_kit));
  }
  form.append("caption_script", opts.caption_script);
  form.append("show_hook_banner", String(opts.show_hook_banner));
  form.append("enable_hook_reordering", String(opts.enable_hook_reordering));
  form.append("enable_silence_trimming", String(opts.enable_silence_trimming));
  if (opts.enable_audio_polish !== undefined) {
    form.append("enable_audio_polish", String(opts.enable_audio_polish));
  }
  if (opts.enable_dereverb !== undefined) {
    form.append("enable_dereverb", String(opts.enable_dereverb));
  }
  if (opts.enable_jumpcuts !== undefined) {
    form.append("enable_jumpcuts", String(opts.enable_jumpcuts));
  }
  if (opts.enable_dynamic_zooms !== undefined) {
    form.append("enable_dynamic_zooms", String(opts.enable_dynamic_zooms));
  }
  if (opts.enable_sfx !== undefined) {
    form.append("enable_sfx", String(opts.enable_sfx));
  }
  if (opts.music_bed !== undefined) {
    form.append("music_bed", opts.music_bed);
  }
  if (opts.enable_broll !== undefined) {
    form.append("enable_broll", String(opts.enable_broll));
  }
  if (opts.custom_prompt && opts.custom_prompt.trim()) {
    form.append("custom_prompt", opts.custom_prompt.trim());
  }
  if (opts.generate_episode_pack !== undefined) {
    form.append("generate_episode_pack", String(opts.generate_episode_pack));
  }
  if (opts.look_preset) form.append("look_preset", opts.look_preset);
  if (opts.look_accent_color) form.append("look_accent_color", opts.look_accent_color);
  if (opts.look_subformat) form.append("look_subformat", opts.look_subformat);
  if (opts.output_aspect) form.append("output_aspect", opts.output_aspect);
  if (opts.full_clip !== undefined) form.append("full_clip", String(opts.full_clip));
  if (opts.enable_hook_swap !== undefined) form.append("enable_hook_swap", String(opts.enable_hook_swap));
  if (opts.script_topic) form.append("script_topic", opts.script_topic);
  if (opts.script_text) form.append("script_text", opts.script_text);

  return new Promise((resolve, reject) => {
    const base = getApiBase();
    if (!base) {
      reject(
        new ApiError(
          503,
          "Video processing worker is not connected yet. Set NEXT_PUBLIC_API_BASE in Amplify to your Modal or FastAPI backend URL and redeploy.",
          "WORKER_UNCONFIGURED"
        )
      );
      return;
    }
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${base}/api/jobs/upload`);
    if (token) {
      xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    }
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as JobRecord);
        } catch {
          reject(new Error("Invalid response JSON from upload endpoint"));
        }
      } else {
        let msg = `Upload failed (${xhr.status})`;
        try {
          const parsed = JSON.parse(xhr.responseText);
          if (parsed?.detail) msg = String(parsed.detail);
        } catch {
          if (xhr.responseText) msg = xhr.responseText;
        }
        if (xhr.status === 401 && !DEV_BYPASS && _onUnauthorized) {
          _onUnauthorized();
        }
        reject(new ApiError(xhr.status, msg));
      }
    };
    xhr.onerror = () => reject(new Error("Network error uploading video"));
    xhr.send(form);
  });
}

export async function listJobs(): Promise<JobRecord[]> {
  return apiFetch<JobRecord[]>("/api/jobs", { cache: "no-store" });
}

export async function getJob(jobId: string): Promise<JobRecord> {
  return apiFetch<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`, {
    cache: "no-store",
  });
}

export async function getClip(jobId: string, clipId: string): Promise<ClipSummary> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  return apiFetch<ClipSummary>(`/api/clips/${ref}`, { cache: "no-store" });
}

export async function getClipSignedUrls(
  jobId: string,
  clipId: string
): Promise<SignedUrlsResponse> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  return apiFetch<SignedUrlsResponse>(`/api/clips/${ref}/signed-urls`, {
    cache: "no-store",
  });
}

export async function getClipDownloadUrl(
  jobId: string,
  clipId: string,
  asset: "video" | "thumb_text" | "thumb_clean"
): Promise<{ asset: string; url: string; expires_in: number }> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  return apiFetch<{ asset: string; url: string; expires_in: number }>(
    `/api/clips/${ref}/download?asset=${asset}`,
    { cache: "no-store" }
  );
}

export async function downloadSignedAsset(
  jobId: string,
  clipId: string,
  asset: "video" | "thumb_text" | "thumb_clean",
  fallbackFilename: string
): Promise<void> {
  const info = await getClipDownloadUrl(jobId, clipId, asset);
  const url = mediaUrl(info.url);
  const a = document.createElement("a");
  a.href = url;
  a.download = fallbackFilename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export async function downloadExportKitZip(
  jobId: string,
  clipId: string,
  _slug?: string,
  includeNle = false
): Promise<void> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  const headers = await authHeaders();
  const qs = includeNle ? "?include_nle=true" : "";
  const res = await fetch(`${getApiBase()}/api/clips/${ref}/bundle${qs}`, { headers });
  if (!res.ok) {
    const parsed = await parseErrorPayload(res);
    if (res.status === 401 && !DEV_BYPASS && _onUnauthorized) {
      _onUnauthorized();
    }
    throw new ApiError(res.status, parsed.detail, parsed.code);
  }
  const blob = await res.blob();
  const disp = res.headers.get("Content-Disposition") || "";
  const match = disp.match(/filename="?([^"]+)"?/i);
  const filename = match ? match[1] : `clipu_${clipId}_kit.zip`;
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export async function fetchProtectedAssetUrl(pathOrUrl: string): Promise<string> {
  const resolved = mediaUrl(pathOrUrl);
  if (!resolved) return "";
  if (resolved.includes("sig=") || resolved.includes("X-Amz-Signature=")) {
    return resolved;
  }
  const headers = await authHeaders();
  const res = await fetch(resolved, { headers });
  if (!res.ok) {
    throw new ApiError(res.status, `Failed to load media (${res.status})`);
  }
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export async function getTemplates(): Promise<CaptionTemplateSpec[]> {
  return apiFetch<CaptionTemplateSpec[]>("/api/templates", { cache: "no-store" });
}

export async function rerenderClipWithTemplate(
  jobId: string,
  clipId: string,
  templateId: string,
  templateOverrides?: Record<string, unknown>,
  extra?: { template_mode?: TemplateMode; preferred_template_ids?: string[] }
): Promise<{ status?: string; render_version?: number; clip?: ClipSummary; video_url?: string; manifest?: ClipManifest }> {
  return apiFetch(
    `/api/clips/${encodeURIComponent(clipId)}/rerender?job_id=${encodeURIComponent(jobId)}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        template_id: templateId,
        template_mode: extra?.template_mode,
        preferred_template_ids: extra?.preferred_template_ids,
        template_overrides: templateOverrides ?? null,
      }),
    }
  );
}

export async function updateClipManifestAndRerender(
  jobId: string,
  clipId: string,
  manifest: ClipManifest,
  rerender = true
): Promise<{
  status?: string;
  render_version?: number;
  render_state?: string;
  clip?: ClipSummary;
  manifest?: ClipManifest;
  video_url?: string;
}> {
  return apiFetch<{
    status?: string;
    render_version?: number;
    render_state?: string;
    clip?: ClipSummary;
    manifest?: ClipManifest;
    video_url?: string;
  }>(
    `/api/clips/${encodeURIComponent(clipId)}/manifest?job_id=${encodeURIComponent(jobId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ manifest, rerender }),
    }
  );
}

export async function patchClipTextLayout(
  jobId: string,
  clipId: string,
  textLayout: TextLayoutConfig
): Promise<{
  job_id: string;
  clip_id: string;
  render_state?: string;
  layout_revision?: number;
  baked_revision?: number;
  text_layout: TextLayoutConfig;
}> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  return apiFetch(
    `/api/clips/${ref}/text-layout`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text_layout: textLayout }),
    }
  );
}

export async function bakeClip(
  jobId: string,
  clipId: string,
  textLayout?: TextLayoutConfig | null
): Promise<{
  job_id: string;
  clip_id: string;
  render_version: number;
  render_state?: string;
  layout_revision?: number;
  baked_revision?: number;
  video_url: string;
  used_fast_bake: boolean;
  rematted_intervals: number[][];
  manifest: ClipManifest;
}> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  return apiFetch(
    `/api/clips/${ref}/bake`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(textLayout ? { text_layout: textLayout } : {}),
    }
  );
}

export async function updateClipThumbnail(
  jobId: string,
  clipId: string,
  payload: {
    active_candidate_index?: number;
    show_text_overlay?: boolean;
    thumbnail_text?: string;
  }
): Promise<{
  status: string;
  thumbnail: ClipManifest["thumbnail"];
  thumbnail_url: string;
  thumbnail_clean_url: string;
  thumb_text_url?: string;
  thumb_clean_url?: string;
  clip: ClipSummary;
}> {
  return apiFetch(
    `/api/clips/${encodeURIComponent(clipId)}/thumbnail?job_id=${encodeURIComponent(jobId)}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export async function generateAiClipThumbnail(
  jobId: string,
  clipId: string,
  payload?: {
    aspect_ratio?: "9:16" | "16:9";
    style_preset?: string;
    headline_text?: string;
    regenerate?: boolean;
    style_hint?: string;
    headline_override?: string;
    custom_prompt?: string;
  }
): Promise<AiThumbnailResponse> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  return apiFetch<AiThumbnailResponse>(`/api/clips/${ref}/thumbnail/ai`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
}

export async function upgradeClipNleKit(
  jobId: string,
  clipId: string
): Promise<NleKitResponse> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  return apiFetch<NleKitResponse>(`/api/clips/${ref}/nle-kit`, {
    method: "POST",
  });
}

export async function getClipNleKitStatus(
  jobId: string,
  clipId: string
): Promise<NleKitStatusResponse> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  return apiFetch<NleKitStatusResponse>(`/api/clips/${ref}/nle-kit/status`, {
    cache: "no-store",
  });
}

export async function listBrandKits(): Promise<BrandKit[]> {
  return apiFetch<BrandKit[]>("/api/brand-kits", { cache: "no-store" });
}

export async function createBrandKit(
  name: string,
  overrides: BrandKit["overrides"]
): Promise<BrandKit> {
  return apiFetch<BrandKit>("/api/brand-kits", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, overrides }),
  });
}

export async function updateBrandKit(
  kitId: string,
  payload: { name?: string; overrides?: BrandKit["overrides"] }
): Promise<BrandKit> {
  return apiFetch<BrandKit>(`/api/brand-kits/${encodeURIComponent(kitId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function deleteBrandKit(kitId: string): Promise<void> {
  await apiFetch(`/api/brand-kits/${encodeURIComponent(kitId)}`, {
    method: "DELETE",
  });
}

export function formatCopyForInstagram(
  clip: Pick<
    ClipSummary,
    "one_line_caption" | "social_caption" | "credit_line" | "ig_hashtags"
  >,
  includeCredit = true
): string {
  const caption = (clip.one_line_caption || clip.social_caption || "").trim();
  const credit = includeCredit ? (clip.credit_line || "").trim() : "";
  const tags = (clip.ig_hashtags || [])
    .slice(0, 5)
    .filter((t) => !/#?(shorts|youtubeshorts)\b/i.test(t))
    .join(" ")
    .trim();
  return [caption, credit, tags].filter(Boolean).join("\n\n");
}

export function formatCopyForYouTube(
  clip: Pick<
    ClipSummary,
    | "yt_shorts_title"
    | "hook_title"
    | "one_line_caption"
    | "social_caption"
    | "credit_line"
    | "yt_hashtags"
  >,
  includeCredit = true
): { title: string; description: string; full: string } {
  const title = (clip.yt_shorts_title || clip.hook_title || "").trim();
  const caption = (clip.one_line_caption || clip.social_caption || "").trim();
  const credit = includeCredit ? (clip.credit_line || "").trim() : "";
  const tags = (clip.yt_hashtags || [])
    .slice(0, 5)
    .filter((t) => !/#?(reels|instareels)\b/i.test(t))
    .join(" ")
    .trim();
  const description = [caption, credit, tags].filter(Boolean).join("\n\n");
  const full = title
    ? description
      ? `Title: ${title}\n\n${description}`
      : title
    : description;
  return { title, description, full };
}

// --- System Health & Storage Cleanup (Dev Only in UI) ---

export async function fetchSystemHealth(): Promise<SystemHealth> {
  return apiFetch<SystemHealth>("/api/system/health", { cache: "no-store" });
}

export async function runSystemCleanup(forceCompleted = true): Promise<CleanupResult> {
  return apiFetch<CleanupResult>("/api/system/cleanup", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ force_completed: forceCompleted }),
  });
}

// --- On-Demand Trending YouTube Discovery (Preview Only, No Auto-Queue) ---

export async function fetchTrendingTop5(): Promise<TrendingTop5Status> {
  return apiFetch<TrendingTop5Status>("/api/discovery/trending-top5", {
    method: "POST",
  });
}

export async function getTrendingTop5Status(): Promise<TrendingTop5Status> {
  return apiFetch<TrendingTop5Status>("/api/discovery/trending-top5", {
    cache: "no-store",
  });
}

export async function dismissTrendingTop5(): Promise<void> {
  await apiFetch<{ ok: boolean }>("/api/discovery/trending-top5", {
    method: "DELETE",
  });
}

// --- Legacy Autopilot Helpers (Gated behind ENABLE_PERSONAL_AUTOPILOT) ---

export async function getAutopilotConfig(): Promise<AutopilotConfig> {
  return apiFetch<AutopilotConfig>("/api/autopilot/config", { cache: "no-store" });
}

export async function updateAutopilotConfig(
  patch: Partial<AutopilotConfig>
): Promise<AutopilotConfig> {
  return apiFetch<AutopilotConfig>("/api/autopilot/config", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function listWatchedChannels(): Promise<WatchedChannel[]> {
  return apiFetch<WatchedChannel[]>("/api/autopilot/channels", { cache: "no-store" });
}

export async function addWatchedChannel(payload: {
  handle_or_url: string;
  category: string;
  region: string;
  language_mode: string;
}): Promise<WatchedChannel> {
  return apiFetch<WatchedChannel>("/api/autopilot/channels", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function toggleWatchedChannel(
  id: number,
  enabled: boolean
): Promise<WatchedChannel> {
  return apiFetch<WatchedChannel>(`/api/autopilot/channels/${id}?enabled=${enabled}`, {
    method: "PATCH",
  });
}

export async function deleteWatchedChannel(id: number): Promise<void> {
  return apiFetch<void>(`/api/autopilot/channels/${id}`, { method: "DELETE" });
}

export async function triggerAutopilotScan(
  dryRun = true
): Promise<AutopilotScanResult> {
  return apiFetch<AutopilotScanResult>("/api/autopilot/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dry_run: dryRun }),
  });
}

export async function getAutopilotHistory(
  statusOrLimit: string | number = 60
): Promise<DiscoveredVideo[]> {
  const qs =
    typeof statusOrLimit === "number"
      ? `limit=${statusOrLimit}`
      : statusOrLimit && statusOrLimit !== "ALL"
      ? `status=${encodeURIComponent(statusOrLimit)}`
      : "limit=60";
  return apiFetch<DiscoveredVideo[]>(`/api/autopilot/history?${qs}`, {
    cache: "no-store",
  });
}

export async function skipDiscoveredVideo(
  id: string | number
): Promise<DiscoveredVideo> {
  return apiFetch<DiscoveredVideo>(`/api/autopilot/history/${id}/skip`, {
    method: "POST",
  });
}

export async function forceQueueDiscoveredVideo(
  id: string | number
): Promise<DiscoveredVideo> {
  return apiFetch<DiscoveredVideo>(`/api/autopilot/history/${id}/queue`, {
    method: "POST",
  });
}

// --- Pro Custom Fonts & Noto Emojis ---

export async function listCustomFonts(): Promise<CustomFontItem[]> {
  return apiFetch<CustomFontItem[]>("/api/fonts", { cache: "no-store" });
}

export async function uploadCustomFont(
  file: File,
  fontName?: string
): Promise<CustomFontItem> {
  const form = new FormData();
  form.append("file", file);
  if (fontName && fontName.trim()) {
    form.append("font_name", fontName.trim());
  }
  return apiFetch<CustomFontItem>("/api/fonts", {
    method: "POST",
    body: form,
  });
}

export async function deleteCustomFont(fontId: string): Promise<void> {
  await apiFetch(`/api/fonts/${encodeURIComponent(fontId)}`, {
    method: "DELETE",
  });
}

export async function listNotoEmojis(): Promise<{ shortcode: string; url: string }[]> {
  return apiFetch<{ shortcode: string; url: string }[]>("/api/emojis", {
    cache: "force-cache",
  });
}

export function emojiPngUrl(shortcode: string): string {
  return `${getApiBase()}/api/emojis/${encodeURIComponent(shortcode)}.png`;
}

// --- Art-Directed Look Presets, Cloner, Approval Table & Teaser Controls ---

export async function listLooks(): Promise<LookPresetSummary[]> {
  const res = await apiFetch<{ looks: LookPresetSummary[] }>("/api/looks", {
    cache: "no-store",
  });
  return res.looks || [];
}

export async function cloneCreatorStyle(
  styleName: string,
  referenceUrls: string[]
): Promise<CustomLookItem> {
  return apiFetch<CustomLookItem>("/api/styles/clone", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ style_name: styleName, reference_urls: referenceUrls }),
  });
}

export async function createScriptJob(opts: CreateJobOptions): Promise<JobRecord> {
  return apiFetch<JobRecord>("/api/jobs/url", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(opts),
  });
}

export async function patchApprovalTable(
  jobId: string,
  clipId: string,
  payload: {
    rows?: { id: string; text?: string; start?: number; end?: number; enabled?: boolean }[];
    pull_quote?: string;
    accent_color?: string;
    music_enabled?: boolean;
  }
): Promise<{
  job_id: string;
  clip_id: string;
  render_state: string;
  needs_incremental_matte: boolean;
  approval_table: ApprovalRow[];
  text_layout: TextLayoutConfig | null;
}> {
  return apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/approval-table`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function disableTeaserIntro(
  jobId: string,
  clipId: string
): Promise<{ render_version: number; render_state: string; manifest?: ClipManifest | null }> {
  return apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/disable-teaser`, {
    method: "POST",
  });
}
