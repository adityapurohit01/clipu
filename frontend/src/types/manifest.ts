export type LayoutType = "TRACK" | "SPLIT" | "SCREENCAST" | "GAMING" | "WIDE_BLUR";

export type CaptionPreset =
  | "hormozi_yellow"
  | "clean_minimal"
  | "neon_pop"
  | "podcast_split";

export type CaptionScript = "original" | "hinglish";

export type PacingMode = "auto_complete" | "punchy" | "deep_dive";

export type STTMode = "auto_cheap" | "hindi_clean" | "hinglish_pro" | "chinese_mixed";

export type ArcType = "joke" | "story" | "insight" | "debate" | "scene";

export type BestPlatform = "youtube_shorts" | "instagram_reels" | "both";

export interface CropKeyframe {
  t: number;
  box: [number, number, number, number];
  zoom?: number;
}

export interface PaneSpec {
  mode: "STATIONARY" | "PAN";
  crop_box: [number, number, number, number];
  keyframes: CropKeyframe[];
}

export interface ShotSpec {
  shot_id: string;
  start: number;
  end: number;
  layout: LayoutType;
  panes: {
    main?: PaneSpec | null;
    top?: PaneSpec | null;
    bottom?: PaneSpec | null;
    [key: string]: PaneSpec | null | undefined;
  };
  caption_y: number;
}

export interface WordItem {
  id: string;
  word: string;
  start: number;
  end: number;
  emphasis: boolean;
}

export interface SegmentSpec {
  source_start: number;
  source_end: number;
  role: "body" | "reordered_hook";
}

export interface ThumbnailCandidate {
  index: number;
  timestamp_sec: number;
  time_sec?: number;
  score: number;
  path: string;
}

export interface ThumbnailSpec {
  active_candidate_index: number;
  show_text_overlay: boolean;
  thumbnail_text: string;
  clean_path?: string;
  rendered_path?: string;
  candidates: ThumbnailCandidate[];
}

export interface BoundaryAdjustments {
  raw_start: number;
  raw_end: number;
  acoustic_tail_sec: number;
  snapped_start_delta: number;
  snapped_end_delta: number;
  snapped_to_shot_boundary: boolean;
  clamped_to_ceiling: boolean;
}

export interface ClipManifest {
  schema_version: string;
  clip_id: string;
  job_id: string;
  virality_score: number;
  yt_shorts_score?: number;
  ig_reels_score?: number;
  best_platform?: BestPlatform;
  arc_type?: ArcType;
  setup_summary?: string;
  payoff_summary?: string;
  virality_reason: string;
  hook_title: string;
  on_screen_hook?: string;
  show_hook_banner?: boolean;
  thumbnail_text?: string;
  one_line_caption?: string;
  yt_shorts_title?: string;
  ig_hashtags?: string[];
  yt_hashtags?: string[];
  scraped_tags_used?: string[];
  credit_line?: string;
  social_caption: string;
  boundary_adjustments?: BoundaryAdjustments;
  source_video: { width: number; height: number; fps: number };
  output_video: { width: number; height: number; fps: number };
  segments: SegmentSpec[];
  shots: ShotSpec[];
  captions: {
    preset: CaptionPreset;
    script?: CaptionScript;
    enabled: boolean;
    words: WordItem[];
  };
  thumbnail?: ThumbnailSpec;
  audio: { target_lufs: number; silence_trim_ms: number };
  metadata?: Record<string, string | number | boolean | null | undefined>;
}

export interface ClipSummary {
  clip_id: string;
  job_id: string;
  virality_score: number;
  yt_shorts_score?: number;
  ig_reels_score?: number;
  best_platform?: BestPlatform;
  arc_type?: ArcType;
  setup_summary?: string;
  payoff_summary?: string;
  hook_title: string;
  on_screen_hook?: string;
  show_hook_banner?: boolean;
  thumbnail_text?: string;
  one_line_caption?: string;
  yt_shorts_title?: string;
  ig_hashtags?: string[];
  yt_hashtags?: string[];
  scraped_tags_used?: string[];
  credit_line?: string;
  social_caption: string;
  virality_reason: string;
  duration_sec: number;
  layouts?: string[];
  video_url: string;
  source_url: string;
  preview_source_url?: string | null;
  thumbnail_url?: string | null;
  thumbnail_clean_url?: string | null;
  thumb_text_url?: string | null;
  thumb_clean_url?: string | null;
  preview_video_url?: string | null;
  preview_thumb_text_url?: string | null;
  preview_thumb_clean_url?: string | null;
  assets_expired?: boolean;
  render_version?: number;
  thumbnail?: ThumbnailSpec | null;
  manifest: ClipManifest;
}

export interface JobRecord {
  id: string;
  job_id?: string;
  user_id?: string | null;
  status: string;
  stage: string;
  progress: number;
  message?: string;
  source_type: string;
  source_value?: string;
  source_url?: string | null;
  original_filename?: string | null;
  source_title?: string | null;
  source_channel_name?: string | null;
  source_category?: string | null;
  source_metadata?: {
    source_title?: string;
    source_channel_name?: string;
    source_category?: string;
  } | null;
  source_duration_sec?: number | null;
  credits_reserved?: number;
  credits_refunded?: boolean;
  is_watermarked?: boolean;
  expires_at?: string | null;
  assets_expired?: boolean;
  openrouter_cost_usd?: number;
  cost_usd?: number;
  error?: string | null;
  created_at: string;
  updated_at: string;
  clips: ClipSummary[];
}

export interface EstimateResponse {
  duration_sec: number;
  estimated_credits: number;
  user_credit_balance: number;
  can_afford: boolean;
  will_watermark: boolean;
  max_allowed_minutes: number;
  plan_tier: string;
  exceeds_tier_limit: boolean;
  source_title?: string | null;
}

export interface UserProfile {
  id: string;
  email: string;
  full_name?: string | null;
  plan_tier: "free" | "starter" | "creator" | "pro";
  credit_balance: number;
}

export interface TierLimits {
  max_minutes: number;
  max_active_jobs: number;
  watermark: boolean;
  retention_days: number;
}

export interface CreditPack {
  code: string;
  name: string;
  tier_name: string;
  credits: number;
  display_price: string;
  display_price_inr?: string;
  amount_minor: number;
  currency: string;
  badge?: string | null;
  features: string[];
}

export interface CreditTransaction {
  id: string;
  delta: number;
  reason: string;
  job_id?: string | null;
  external_payment_id?: string | null;
  metadata?: Record<string, unknown> | null;
  created_at: string;
}

export interface BillingMeResponse {
  user: UserProfile;
  limits: TierLimits;
  payment_provider: string;
  transactions: CreditTransaction[];
}

export interface BillingBalanceResponse {
  credit_balance: number;
  plan_tier: string;
  payment_provider: string;
  user: UserProfile;
  limits: TierLimits;
}

export interface CheckoutResponse {
  order_id: string;
  provider: string;
  checkout_url: string;
  provider_checkout_id?: string | null;
}

export interface MockCompleteResponse {
  status: string;
  already_processed?: boolean;
  order_id: string;
  credits_granted: number;
  credit_balance: number;
  plan_tier: string;
}

export interface PresignedUploadResponse {
  upload_url: string;
  object_key: string;
  expires_in: number;
  method: string;
  headers: Record<string, string>;
}

export interface SignedUrlsResponse {
  video_url: string;
  thumb_text_url: string | null;
  thumb_clean_url: string | null;
  source_url: string | null;
  expires_in: number;
}

export interface AutopilotConfig {
  autopilot_enabled: boolean;
  schedule_hour: number;
  schedule_minute: number;
  daily_limit: number;
  auto_queue: boolean;
  enabled_categories: string[];
  enabled_regions: string[];
  enabled?: boolean;
  cron_hour?: number;
  cron_minute?: number;
  categories?: string[];
  regions?: string[];
  next_run_at?: string | null;
  last_run_at?: string | null;
}

export interface WatchedChannel {
  id: number;
  channel_id: string;
  name: string;
  category: "comedy" | "vlog" | "gaming_stream" | "podcast";
  region: "IN" | "US" | "GLOBAL";
  language_mode: STTMode;
  median_views: number;
  enabled: boolean;
}

export interface DiscoveredVideo {
  id?: number;
  youtube_video_id: string;
  channel_id: string;
  channel_name: string;
  category: string;
  title: string;
  thumbnail_url: string;
  published_at?: string | null;
  duration_sec: number;
  view_count: number;
  like_count: number;
  comment_count: number;
  velocity_per_hr: number;
  views_per_hour?: number;
  outlier_multiplier: number;
  trend_score: number;
  llm_clippability_reason: string;
  status: string;
  clipforge_job_id?: string | null;
  discovered_at: string;
  processed_at?: string | null;
}

export interface AutopilotScanResult {
  dry_run: boolean;
  total_scanned: number;
  after_prefilters: number;
  after_dedup: number;
  selected_count: number;
  picks: DiscoveredVideo[];
  discovered_total?: number;
  queued_job_ids?: string[];
  selected?: DiscoveredVideo[];
}

export interface TrendingTop5Status {
  scanning: boolean;
  progress_msg?: string;
  error?: string | null;
  updated_at?: string | null;
  result?: AutopilotScanResult | null;
}

export interface SystemHealth {
  yt_dlp_version: string | null;
  yt_dlp_ejs_installed: boolean;
  js_runtime: {
    name: "deno" | "node" | null;
    version: string | null;
    status: "ok" | "missing";
  };
  ffmpeg_ok: boolean;
  h264_amf_available: boolean;
  libass_available: boolean;
  cookies_file_status: "not_configured" | "ok" | "missing_or_unreadable";
  hardware?: {
    device?: string;
    video_encoder?: string;
    cuda_vram_mb?: number;
    parallelism?: {
      clip_render_workers: number;
      stt_batch_size: number;
      vision_batch_size: number;
      upload_workers: number;
      ffmpeg_threads_per_worker: number;
    };
  };
  storage: {
    free_disk_gb: number;
    raw_cache_bytes: number;
    rendered_outputs_bytes: number;
  };
}

export interface CleanupResult {
  deleted_files_count: number;
  skipped_locked_count: number;
  freed_bytes: number;
  remaining_raw_bytes: number;
  jobs_swept: number;
}
