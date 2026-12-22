export type LayoutType = "TRACK" | "SPLIT" | "SCREENCAST" | "GAMING" | "WIDE_BLUR";

export type CaptionPreset =
  | "hormozi_yellow"
  | "clean_minimal"
  | "neon_pop"
  | "podcast_split";

export type TemplateCategory = "classic" | "hindi_hinglish" | "depth";
export type TemplateTier = "free" | "paid";
export type TemplateMode = "single" | "auto" | "auto_preferred";

export interface DirectorForegroundSegment {
  start_sec: number;
  end_sec: number;
  template_id: string;
  variant?: string | null;
  role: string;
  reason?: string;
}

export interface DirectorDepthBeat {
  text: string;
  start_sec: number;
  end_sec: number;
  template_id: string;
  variant?: string | null;
  emphasis: "hook" | "punchline" | "number";
}

export interface TemplateDirectorPlan {
  schema_version: string;
  mode: TemplateMode;
  detected_category: string;
  detected_tone: string;
  reasoning_summary: string;
  body_template_id: string;
  foreground_segments: DirectorForegroundSegment[];
  depth_beats: DirectorDepthBeat[];
}

export interface CaptionTemplateSpec {
  schema_version: string;
  template_id: string;
  name: string;
  tagline: string;
  director_role?: string;
  tier: TemplateTier;
  category: TemplateCategory;
  case_transform: "upper" | "lower" | "sentence" | "none";
  max_words_per_line: number;
  latin: {
    font_name: string;
    font_size: number;
    emphasis_font_name?: string | null;
  };
  devanagari: {
    font_name: string;
    font_size: number;
    emphasis_font_name?: string | null;
  };
  colors: {
    primary_hex: string;
    active_hex: string;
    accent_hex: string;
    outline_hex: string;
    pill_palette_hex: string[];
    pill_bg_hex?: string | null;
    pill_bg_opacity?: number;
  };
  style: {
    outline: number;
    shadow: number;
    blur: number;
    active_scale_pct: number;
    animation: string;
    has_pill_layer: boolean;
    has_depth_hero: boolean;
    has_top_teaser: boolean;
  };
  depth?: {
    latin_hero_font: string;
    latin_hero_size: number;
    devanagari_hero_font: string;
    hero_colors_hex: string[];
    variants?: Record<string, Record<string, string>>;
  } | null;
}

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
  confidence?: number;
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

export interface AiThumbnailVariant {
  index: number;
  path: string;
  prompt?: string;
  model_used?: string;
  cost_usd?: number;
}

export interface ThumbnailSpec {
  active_candidate_index: number;
  show_text_overlay: boolean;
  thumbnail_text: string;
  clean_path?: string;
  rendered_path?: string;
  candidates: ThumbnailCandidate[];
  ai_generation_count?: number;
  ai_variants?: AiThumbnailVariant[];
}

export interface AiThumbnailResponse {
  job_id: string;
  clip_id: string;
  aspect_ratio?: "9:16" | "16:9";
  cached?: boolean;
  image_url: string;
  thumbnail_url: string;
  thumbnail_clean_url: string;
  thumbnail_ai_9x16_url?: string;
  thumbnail_ai_16x9_url?: string;
  model_used: string;
  cost_usd: number;
  ai_generation_count: number;
  remaining_for_clip: number;
  ai_thumb_count?: number;
  ai_thumb_limit?: number;
  thumbnail: ThumbnailSpec;
}

export type DepthMode = "selective_burst" | "full_clip";
export type DepthRenderMode = "hero_only" | "full_behind" | "front_only";

export interface DepthHeroBeat {
  text: string;
  start_sec: number;
  end_sec: number;
  emphasis: "hook" | "punchline" | "number";
  template_id?: string | null;
  variant?: string | null;
  y_pos?: number | null;
  promote_to_front?: boolean;
}

export interface ScenePersonZone {
  slot: "primary" | "top" | "bottom" | "left" | "right";
  face_box: [number, number, number, number];
  torso_box: [number, number, number, number];
  track_id?: number | null;
}

export interface SceneLayoutSegment {
  shot_id: string;
  start_sec: number;
  end_sec: number;
  layout: LayoutType;
  person_count: number;
  zones: ScenePersonZone[];
  clear_seam_band?: [number, number] | null;
}

export interface SceneLayoutMap {
  schema_version: string;
  canvas: { width: number; height: number };
  segments: SceneLayoutSegment[];
}

export interface TextLayoutWord {
  text: string;
  start_sec: number;
  end_sec: number;
  emphasis: boolean;
  confidence?: number;
}

export interface TextLayoutForegroundCue {
  id: string;
  segment_index: number;
  template_id: string;
  variant?: string | null;
  start_sec: number;
  end_sec: number;
  lines: string[];
  words: TextLayoutWord[];
  x_px: number;
  y_px: number;
  ai_x_px: number;
  ai_y_px: number;
  scale: number;
  rotation_deg: number;
  anchor: "center";
  layer: "front";
  is_user_overridden: boolean;
}

export interface TextLayoutDepthBeat {
  id: string;
  template_id: string;
  variant?: string | null;
  start_sec: number;
  end_sec: number;
  emphasis: "hook" | "punchline" | "number";
  lines: string[];
  x_px: number;
  y_px: number;
  ai_x_px: number;
  ai_y_px: number;
  scale: number;
  rotation_deg: number;
  anchor: "center";
  layer: "behind" | "front";
  promote_to_front?: boolean;
  is_user_overridden: boolean;
}

export type HookBarStyle = "shamani_dark" | "vermilion_pill" | "minimal_paper";

export interface WatermarkRect {
  x: number;
  y: number;
  w: number;
  h: number;
  anchor?: string;
}

export interface HookBarLayout {
  enabled: boolean;
  kicker: string;
  title: string;
  x_px: number;
  y_px: number;
  scale: number;
  rotation_deg: number;
  style: HookBarStyle;
  effective_start_sec?: number;
  is_user_overridden?: boolean;
}

export interface EmojiOverlaySpec {
  id: string;
  shortcode: string;
  start_sec: number;
  end_sec: number;
  x_px: number;
  y_px: number;
  size_px: number;
  is_user_overridden?: boolean;
}

export type MusicBedType =
  | "none"
  | "auto"
  | "lofi_podcast"
  | "tech_minimal"
  | "cinematic_tension";

export interface BrollBeatSpec {
  id: string;
  query: string;
  start_sec: number;
  end_sec: number;
  score: number;
  object_key?: string;
  local_path?: string;
  provider?: string;
  enabled?: boolean;
}

export interface PolishFxConfig {
  enable_dynamic_zooms: boolean;
  enable_sfx: boolean;
  music_bed: MusicBedType;
  enable_broll: boolean;
}

export interface TextLayoutConfig {
  schema_version: string;
  canvas: { width: number; height: number };
  foreground_cues: TextLayoutForegroundCue[];
  depth_beats: TextLayoutDepthBeat[];
  hook_bar?: HookBarLayout | null;
  watermark_rect?: WatermarkRect | null;
  progress_bar_enabled?: boolean;
  emoji_overlays?: EmojiOverlaySpec[];
  broll_beats?: BrollBeatSpec[];
  fx?: PolishFxConfig;
}

export interface EpisodeChapter {
  timestamp: string;
  title: string;
}

export interface EpisodePack {
  youtube_chapters: EpisodeChapter[];
  show_notes: string;
  key_takeaways: string[];
  linkedin_post: string;
  x_thread: string[];
}

export interface CustomFontItem {
  id: string;
  user_id: string;
  font_name: string;
  original_filename: string;
  ext: string;
  file_size_bytes: number;
  file_url: string;
  created_at: string;
}

export interface BrandKit {
  id: string;
  user_id: string;
  name: string;
  overrides: {
    font_name?: string;
    primary_hex?: string;
    active_hex?: string;
    outline?: number;
    [key: string]: unknown;
  };
  created_at: string;
  updated_at: string;
}

export interface NleKitResponse {
  job_id: string;
  clip_id: string;
  status?: string;
  nle_unlocked: boolean;
  credits_charged: number;
  bundle_url: string;
  files: string[];
}

export interface NleKitStatusResponse {
  job_id: string;
  clip_id: string;
  status: string;
  nle_unlocked: boolean;
  nle_built_revision: number;
  credits_charged: number;
  progress_pct: number;
  message: string;
  error?: string | null;
  bundle_url: string;
  files: string[];
}

export interface DepthPreviewFrameResponse {
  image_base64: string;
  template_id: string;
  hero_text: string;
  used_real_matte: boolean;
  message: string;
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
  watermark?: boolean;
  is_watermarked?: boolean;
  watermark_rect?: WatermarkRect | null;
  render_state?: "preview_ready" | "dirty_layout" | "baking" | "baked_current" | "bake_failed" | string;
  layout_revision?: number;
  baked_revision?: number;
  confidence_available?: boolean;
  thumbnail_ai_9x16_url?: string;
  thumbnail_ai_16x9_url?: string;
  ai_thumb_count?: number;
  ai_thumb_limit?: number;
  has_headroom_portrait?: boolean;
  depth_mode?: DepthMode;
  depth_render_mode?: DepthRenderMode;
  hero_y_offset?: number;
  hero_scale?: number;
  matte_choke_px?: number | null;
  matte_feather_px?: number | null;
  depth_applied?: boolean;
  depth_fallback_reason?: string;
  depth_matte_intervals?: number[][];
  scene_layout_map?: SceneLayoutMap | null;
  text_layout?: TextLayoutConfig | null;
  depth_hero_beats?: DepthHeroBeat[];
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
    template_id?: string | null;
    template_mode?: TemplateMode;
    preferred_template_ids?: string[];
    template_plan?: TemplateDirectorPlan | null;
    template_overrides?: Record<string, unknown>;
    script?: CaptionScript;
    enabled: boolean;
    confidence_available?: boolean;
    words: WordItem[];
  };
  thumbnail?: ThumbnailSpec;
  audio: {
    target_lufs: number;
    silence_trim_ms: number;
    enable_audio_polish?: boolean;
    enable_dereverb?: boolean;
    enable_jumpcuts?: boolean;
    trim_start_sec?: number;
    trim_end_sec?: number | null;
    cut_intervals?: number[][];
  };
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
  watermark?: boolean;
  is_watermarked?: boolean;
  watermark_rect?: WatermarkRect | null;
  render_state?: "preview_ready" | "dirty_layout" | "baking" | "baked_current" | "bake_failed" | string;
  layout_revision?: number;
  baked_revision?: number;
  confidence_available?: boolean;
  thumbnail_ai_9x16_url?: string;
  thumbnail_ai_16x9_url?: string;
  ai_thumb_count?: number;
  ai_thumb_limit?: number;
  has_headroom_portrait?: boolean;
  depth_mode?: DepthMode;
  depth_render_mode?: DepthRenderMode;
  hero_y_offset?: number;
  hero_scale?: number;
  matte_choke_px?: number | null;
  matte_feather_px?: number | null;
  depth_hero_beats?: DepthHeroBeat[];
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
  preview_clean_video_url?: string | null;
  preview_depth_matte_url?: string | null;
  preview_thumb_text_url?: string | null;
  preview_thumb_clean_url?: string | null;
  depth_proxy_url?: string | null;
  preview_depth_proxy_url?: string | null;
  nle_unlocked?: boolean;
  brand_kit_id?: string | null;
  depth_applied?: boolean;
  depth_fallback_reason?: string;
  depth_matte_intervals?: number[][];
  scene_layout_map?: SceneLayoutMap | null;
  text_layout?: TextLayoutConfig | null;
  assets_expired?: boolean;
  render_version?: number;
  template_id?: string;
  template_mode?: TemplateMode;
  preferred_template_ids?: string[];
  template_plan?: TemplateDirectorPlan | null;
  editorial_genre?: string;
  hook_mode?: string;
  has_teaser_intro?: boolean;
  critic_scorecard?: CriticScorecardBundle | null;
  look_preset?: string;
  look_accent_color?: string | null;
  approval_table?: ApprovalRow[];
  rendered_16x9_url?: string | null;
  thumbnail?: ThumbnailSpec | null;
  manifest: ClipManifest;
}

export interface ApprovalRow {
  id: string;
  time_range: string;
  start: number;
  end: number;
  kind: "behind_head_word" | "pull_quote" | "cutaway" | "sfx" | "scene";
  text: string;
  primitive?: string | null;
  enabled: boolean;
}

export interface CriticScorecardItem {
  pass_stage: "pass_a" | "pass_b";
  axes?: {
    hook?: number;
    clarity?: number;
    pacing?: number;
    visual?: number;
    brief_fit?: number;
  };
  overall_score: number;
  passed: boolean;
  notes?: string[];
  lint_warnings?: string[];
  visual_notes?: string[];
  failing_agents?: string[];
}

export interface CriticScorecardBundle {
  pass_a?: CriticScorecardItem | null;
  pass_b?: CriticScorecardItem | null;
}

export interface LookPresetSummary {
  preset_id: string;
  display_name: string;
  tagline: string;
  default_aspect: string;
  supported_aspects: string[];
  matting_requirement: string;
  accent_hex: string;
  is_faceless: boolean;
  is_custom: boolean;
  custom_id?: string | null;
}

export interface CustomLookItem {
  id: string;
  user_id: string;
  name: string;
  preset_id: string;
  source_summary: Record<string, unknown>;
  preset_config: Record<string, unknown>;
  created_at: string;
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
  target_clips?: number;
  stt_mode?: string;
  caption_script?: CaptionScript | string;
  template_id?: string;
  template_mode?: TemplateMode;
  preferred_template_ids?: string[];
  template_overrides?: Record<string, unknown> | null;
  brand_kit_id?: string | null;
  depth_mode?: DepthMode;
  include_nle_kit?: boolean;
  enable_audio_polish?: boolean;
  enable_dereverb?: boolean;
  enable_jumpcuts?: boolean;
  enable_dynamic_zooms?: boolean;
  enable_sfx?: boolean;
  music_bed?: MusicBedType;
  enable_broll?: boolean;
  custom_prompt?: string | null;
  look_preset?: string;
  look_accent_color?: string | null;
  look_subformat?: string | null;
  output_aspect?: string;
  enable_hook_swap?: boolean;
  script_topic?: string | null;
  episode_pack?: EpisodePack | null;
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
  multiplier?: number;
  user_credit_balance: number;
  can_afford: boolean;
  will_watermark: boolean;
  max_allowed_minutes: number;
  plan_tier: string;
  exceeds_tier_limit: boolean;
  tier_eligible?: boolean;
  ineligible_code?: string;
  ineligible_reason?: string;
  nle_upgrade_credits_per_clip?: number;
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
  depth_proxy_url?: string | null;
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
