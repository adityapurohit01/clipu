import {
  AutopilotConfig,
  AutopilotScanResult,
  BillingBalanceResponse,
  BillingMeResponse,
  CaptionPreset,
  CaptionScript,
  CheckoutResponse,
  CleanupResult,
  ClipManifest,
  ClipSummary,
  CreditPack,
  CreditTransaction,
  DiscoveredVideo,
  EstimateResponse,
  JobRecord,
  MockCompleteResponse,
  PacingMode,
  PresignedUploadResponse,
  STTMode,
  SignedUrlsResponse,
  SystemHealth,
  TrendingTop5Status,
  WatchedChannel,
} from "@/types/manifest";

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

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
  isInsufficientCredits: boolean;
  isTooLarge: boolean;
  isNotFound: boolean;
  isExpired: boolean;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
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

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    if (Array.isArray(data?.detail)) {
      return data.detail.map((d: { msg?: string }) => d?.msg || JSON.stringify(d)).join("; ");
    }
    return JSON.stringify(data);
  } catch {
    return (await res.text()) || `HTTP ${res.status}`;
  }
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = await authHeaders(
    init.headers instanceof Headers
      ? Object.fromEntries(init.headers.entries())
      : (init.headers as Record<string, string> | undefined)
  );
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
  });
  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    if (res.status === 401 && !DEV_BYPASS && _onUnauthorized) {
      _onUnauthorized();
    }
    throw new ApiError(res.status, detail);
  }
  if (res.status === 204) {
    return undefined as unknown as T;
  }
  return res.json() as Promise<T>;
}

export function mediaUrl(path?: string | null): string {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("blob:")) {
    return path;
  }
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

export interface CreateJobOptions {
  target_clips: number;
  max_duration_sec: number;
  pacing_mode: PacingMode;
  stt_mode: STTMode;
  caption_preset: CaptionPreset;
  caption_script: CaptionScript;
  show_hook_banner: boolean;
  enable_hook_reordering: boolean;
  enable_silence_trimming: boolean;
  r2_object_key?: string;
  original_filename?: string;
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

export async function estimateUrlJob(url: string): Promise<EstimateResponse> {
  return apiFetch<EstimateResponse>("/api/jobs/estimate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
}

export async function estimateFileJob(file: File): Promise<EstimateResponse> {
  const form = new FormData();
  form.append("file", file);
  return apiFetch<EstimateResponse>("/api/jobs/estimate", {
    method: "POST",
    body: form,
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
  form.append("caption_script", opts.caption_script);
  form.append("show_hook_banner", String(opts.show_hook_banner));
  form.append("enable_hook_reordering", String(opts.enable_hook_reordering));
  form.append("enable_silence_trimming", String(opts.enable_silence_trimming));

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/api/jobs/upload`);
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
  _slug?: string
): Promise<void> {
  const ref = encodeURIComponent(`${jobId}:${clipId}`);
  const headers = await authHeaders();
  const res = await fetch(`${API_BASE}/api/clips/${ref}/bundle`, { headers });
  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    if (res.status === 401 && !DEV_BYPASS && _onUnauthorized) {
      _onUnauthorized();
    }
    throw new ApiError(res.status, detail);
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

export async function updateClipManifestAndRerender(
  jobId: string,
  clipId: string,
  manifest: ClipManifest,
  rerender = true
): Promise<{ status: string; render_version?: number; clip?: ClipSummary; video_url?: string }> {
  return apiFetch<{ status: string; render_version?: number; clip?: ClipSummary; video_url?: string }>(
    `/api/clips/${encodeURIComponent(clipId)}/manifest?job_id=${encodeURIComponent(jobId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ manifest, rerender }),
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
