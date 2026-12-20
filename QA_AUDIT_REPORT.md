# Clipu End-to-End QA & Systems Audit Report

**Audit Date:** 2026-12-20  
**Scope:** Full-stack live verification of Clipu (Backend, Worker Pipeline, OpenRouter AI, FFmpeg/MODNet Media, Billing/Auth/Gating, Desktop `1440×900` & Mobile `390×844` / `360×800` UI)  
**Mode:** Audit-Only (Zero code modified during audit)

---

## 1. Executive Scorecard

| Metric | Score / Verdict | Notes |
| --- | --- | --- |
| **Overall Working Score** | **7.4 / 10** | Core pipeline, DB billing, tier gating, deferred bake, and WebGL2 preview work; knocked down by synchronous `nle-kit` >120s timeout / 5.07 GB RAM spike, missing `/brand-kit` route (`404`), double Free watermark, and missing UI controls. |
| **Overall Output Quality Score** | **6.3 / 10** | `meta/muse-image-2` AI cover is 9/10 and MODNet matting edges are clean, but Free renders burn a **double watermark**, `SPLIT` depth fallback burns clipped `240px` `"Y HIGHLIG"` across faces, Paid renders output deprecated `yuvj420p` (`pc`), and OpenRouter STT gives flat `1.0` word confidence. |
| **Mobile Readiness Score** | **4.8 / 10** | Zero horizontal `documentElement` overflow and working `touch-action: none` caption drag, but fails iOS `>=16px` input font rule everywhere (`12–14px`), has `39–299` touch targets `<44×44px`, lacks the `/jobs/[id]` 5-tab mobile dock & scrubber, clips `/billing` ledger table (`436px`), and lacks template snap-scroll. |
| **Launch Readiness Verdict** | **NEEDS FIXES** | **Not ready for public self-serve launch** until P0/P1 blockers (Double Free watermark, `SPLIT` 240px text overflow, sync `nle-kit` 5 GB RAM/timeout, `/brand-kit` 404, iOS `<16px` inputs, missing mobile dock/scrubber, and `/clips/[clipId]` white-on-cream contrast) are resolved. |

### Automated Build & Test Baseline
- **`pytest -v`:** **`112 passed, 2 warnings in 210.49s`** (exit code `0`)
  - Warnings: `DeprecationWarning: 'HTTP_422_UNPROCESSABLE_ENTITY'` & `'HTTP_413_REQUEST_ENTITY_TOO_LARGE'` in `backend/api/fonts.py:165` / FastAPI routing.
- **`cd frontend && npx tsc --noEmit`:** **Passed** (exit code `0`, 0 TypeScript errors).
- **`cd frontend && npm run build`:** **Passed** (exit code `0`, 9 App Router routes compiled: `/`, `/_not-found`, `/autopilot`, `/billing`, `/dashboard`, `/jobs/[jobId]`, `/jobs/[jobId]/clips/[clipId]`, `/login`, `/signup`). Note: `brand-kit`, `contact`, `privacy`, `refunds`, `terms` are empty directories in `frontend/src/app/`.

---

## 2. Master Feature Audit Table (1.1 – 11.4)

| ID | Feature | Status | Working (/10) | Quality (/10) | Key Finding |
| --- | --- | --- | --- | --- | --- |
| **1.1** | Auth & Tenant Isolation | PASS | 9 | 9 | `DEV_AUTH_BYPASS` resolves cleanly; JWT auth + cross-tenant `404` on `/api/fonts/{id}/file` & clip/thumbnail routes verified. |
| **1.2** | Billing Catalog & ₹99 Micro-Pack | PARTIAL | 8 | 5 | Live pack is `micro_99` (`₹99 / $1.49`, `15` cr), not `micro_25`; **INR pricing inversion**: `micro_99` (`₹6.60/cr`) is cheaper/credit than `starter_100` (`₹7.49/cr`). Mobile `/billing` ledger table (`435.89px`) overflows container; `Export Quality` touches `Clean HD` (`0px` gap). |
| **1.3** | Free vs. Paid Tier Gating | PASS | 10 | 9 | Free JWT blocked with `403 DEPTH_REQUIRES_PAID` on `eclipse_depth` (Single) & `monument_kumar_depth` (Multi-Pick); Free Auto Director uses only 8 free templates. |
| **1.4** | Atomic Credits & Refunds | PASS | 10 | 10 | Verified `30 -> 20 -> 30` credit reserve & idempotent refund with `signup_bonus`, `job_debit`, `job_refund` ledger rows and SQLite FK enforcement. |
| **1.5** | Custom `.ttf`/`.otf` Font Uploads (Pro) | PARTIAL | 6 | 3 | Backend `POST /api/fonts` blocks Free (`403 FONT_REQUIRES_PRO`), accepts Pro `.ttf` (`201`), blocks cross-tenant (`404`), but returns `422` (not `400`) on invalid magic bytes. **Frontend `/brand-kit` is HTTP 404** and no Brand Kit UI exists on `/dashboard`. |
| **2.1** | Direct Video Upload (`/dashboard`) | PASS | 10 | 9 | `test_input_a.mp4` (`job_fb22ec0afe`) completed end-to-end in `96.2s`; `test_input_b_split.mp4` (`job_e52de072a2`) in `39.8s`. |
| **2.2** | Full YouTube URL Multi-Clip Pipeline | PARTIAL | 7 | 6 | `/api/jobs/estimate` returned accurate `12 / 17 / 23` cr (`1.0x / 1.5x / 2.0x`) for 11m03s video; `yt-dlp` capped at `1920×1080`. However, live YT job (`job_e863d513a4`) ran **>11 min** and was still rendering clip 1/2 (`102.4s` + `144.1s`) on `local_amd` CPU. |
| **2.3** | 3-Point Language Detection & `faster-whisper` | PARTIAL | 7 | 5 | Zero stray Soniox refs. 10%/50%/85% slicing ran on YT job, but CPU `large-v3-turbo` added ~3.5m and misvoted Hinglish comedy as `"en"` (triggering slow CPU `wav2vec2`). OpenRouter STT returns no word probs, leaving **all 1,138 words at `confidence: 1.0`** (`0` low-conf flags); `"arranged"` misheard as `"in"`. |
| **2.4** | Prompt-to-Clip Custom Search | PASS | 9 | 8 | `custom_prompt` (`"marriage joke"`, `"unhappy marriage"`) verified passing into `worker/highlights.py` (`curate_highlights` & `generate_episode_pack`). |
| **2.5** | Source Episode Pack | PARTIAL | 9 | 7 | Chapters, Show Notes, LinkedIn, X Thread generated on `job_fb22ec0afe`, bundled in `episode_notes.txt`, Copy buttons work. **UI renders double numbering (`1/ 1/`, `2/ 2/`)** in X Thread (`final_step_39.png`). |
| **3.1** | Studio Audio Polish | PASS | 9 | 8 | Neural denoise/afftdn + 2-pass `-14 LUFS` + music bypass ran without FFmpeg errors (`audio_polish_ok=true`). Note: `backend/main.py` omits `logging.basicConfig(INFO)`, hiding worker logs from `backend_qa.log`. |
| **3.2** | Silero VAD Silence & Filler Jump-Cuts | PASS | 9 | 8 | Cut 1.5s dead air + `"um"` filler cleanly, remapped word timestamps (`Hello 0.12-0.52`, `world 0.62-1.12`, `today 1.64-2.24`), and verified in `worker/pipeline.py:139-175` to run strictly before `detect_shots`/spatial/matting. |
| **4.1** | Spatial Person Mapper | PASS | 10 | 9 | Accurately mapped 1-person `TRACK` (`face_box`, `torso_box`) on Input A and 2-person `SPLIT` (`top`/`bottom` + `clear_seam_band: [850, 1070]`) on Input B. |
| **4.2** | Smart Placement Solver | PASS | 9 | 8 | Kept foreground captions inside 2026 safe zone (`y=1080/1150`) with `lines[]`. On Input A, depth word `"LOVE OR"` at `y=480/510` sits directly behind the speaker's head so middle letters are occluded (`job_a_clp_01_frame1.png`). |
| **5.1** | Template Modes (`/dashboard`) | PASS | 9 | 8 | `Auto Director`, `Multi-Pick Auto (2-4)`, `Single Style` + 10 templates wired on both Upload & YouTube tabs. Minor: sparkle icon remains on Auto Director banner (`step_12_shot_1_dashboard_1440x900.png`). |
| **5.2** | Auto Director Guardrails | PARTIAL | 9 | 7 | Selected `desi_podcast_pill` + `beast_pop` + `eclipse_depth` cleanly within pool/bounds. **Bug:** `reasoning_summary` hard-truncates mid-word at 320 chars (`"Foreground is split a"`). |
| **5.3** | Devanagari & Multi-Style `.ass` Integrity | PASS | 9 | 9 | Verified NFC, `\fsp0`, `Layer: 0` pill, zero `\pos`+`\move` conflicts, `:shaping=complex`, `Noto Sans Devanagari` on `HookBanner` (`qa_devanagari.ass`). |
| **6.1** | Clip-First, Matte-Second & Rebasing | PASS | 10 | 9 | Matting executes strictly on rebased clip-relative `depth_hero_beats`, never on full YT source videos. |
| **6.2** | Thread-Safe Singleton & Cleanup | PASS | 9 | 9 | Single MODNet session init and temp matte cleanup verified. |
| **6.3** | Mixed-Layout Fallback | PARTIAL | 8 | 3 | `SPLIT` Job B set `depth_applied=False` (`non_portrait_layout`), **HOWEVER `depth_hero.ass` STILL burned in foreground at `240px` (`"Y HIGHLIG"` clipped off both screen edges across the top speaker)** (`job_b_split_frame.png`). |
| **6.4** | Audio-Included Depth Proxy | PARTIAL | 8 | 7 | `stacked_depth_proxy.mp4` has `-color_range pc` and `aac 48000Hz` audio, **but resolution is `360×1280` (`360×640` stacked), NOT `540×1920`**. |
| **7.1** | Draggable Top Hook Bar & Progress Bar | PARTIAL | 6 | 5 | Animated `\p1` progress bar works (`y=1270`). `HookBar` drags on canvas, **but `worker/captions.py:825` suppresses `HookBar` completely from `foreground_captions.ass` whenever an opening depth beat exists** (WYSIWYG mismatch). |
| **7.2** | Noto Color Emoji PNG Sync | PASS | 9 | 8 | Zero color emoji glyphs in `.ass`; `heart.png` composited cleanly via FFmpeg `overlay` (`job_a_clp_01_frame1.png`). Minor: `em_004` end (`16.81s`) extends past jumpcut duration (`15.69s`). |
| **7.3** | Dynamic Zooms, CC0 SFX & Ducked Music | PASS | 9 | 8 | `1.07x` zooms, `adelay` SFX, and `sidechaincompress` with `lofi_podcast_bed` compiled cleanly in FFmpeg on Job A. |
| **7.4** | Semantic Stock B-Roll | BLOCKED | N/A | N/A | `PIXABAY_API_KEY` & `COVERR_API_KEY` unset in `.env`; gracefully skipped (`broll_beats=None`) without crash (`pytest` mocked tests passed). |
| **8.1** | Unstitched Live Preview (`/jobs/[id]`) | PARTIAL | 8 | 6 | Zero `401`s on signed media URLs; WebGL2 renders with 0 console/WebGL errors. **However, `render_state` (`preview_ready` / `baked_current`) does NOT exist anywhere**, and Desktop WebGL canvas opens black at `0:00` until played. |
| **8.2** | Click, Drag, Slide & Persist | PARTIAL | 7 | 6 | Caption drag fires `PATCH /text-layout` (`200`) and persists across reload; Safe Zones works. **Missing:** Undo/Redo buttons, Person Map toggle, and scrubber slider. |
| **8.3** | Transcript Editing & Strike-to-Cut | PARTIAL | 8 | 6 | Inline spelling edits & Strike-to-Cut work in UI, **but `<0.65` red confidence underlines never trigger on real OpenRouter STT jobs** because confidence defaults to `1.0`. |
| **8.4** | Fast Single-Flight Deferred Bake | PASS | 9 | 9 | `POST /bake` returned `200`, reused `depth_matte.mp4` (`used_fast_bake=true`, zero re-matting). |
| **8.5** | `ffprobe` & Visual Frame Inspection | PARTIAL | 8 | 7 | `1080×1920`, `aac 48000Hz`, `+faststart`, `<= 179.5s`, clean `thumbnail_clean.jpg`. **Bug:** Paid `rendered.mp4` outputs deprecated **`yuvj420p` (`pc`)** instead of `yuv420p` (`tv`). |
| **8.6** | Pro NLE Kit (`ZIP_STORED`) & Timelines | PARTIAL | 5 | 7 | Bundle is 100% `ZIP_STORED` with valid `.otio`, `_premiere.xml`, `.fcpxml`, `.srt`, `.ass`, `episode_notes.txt`, and `470/470` matching `_luma_matte.mp4` (`pc`). **P1 Bug:** `POST /api/clips/{id}/nle-kit` runs full-clip MODNet **synchronously** in the HTTP handler, hitting **5.07 GB RAM** and **>3 min** on a 22s clip (`120s` client ReadTimeout). |
| **9.1** | Strictly On-Demand AI Thumbnail Guardrail | PASS | 10 | 10 | Zero `/api/v1/images` calls during normal job creation. |
| **9.2** | AI Thumbnail API, Caching & Cap | PARTIAL | 7 | 7 | Live `meta/muse-image-2` succeeded (`$0.01`); `thumbnail_clean.jpg` untouched; `429` cap after 3 & cross-tenant `404` work. **Missing:** `aspect_ratio` (`16:9` unsupported, hardcoded `9:16`) and `regenerate=false` cache check. |
| **9.3** | Fallback & Devanagari Safety | PARTIAL | 7 | 4 | `seedream-5-0-flash` fallback works in mocked `pytest`, **but local Pillow Devanagari compositing does NOT exist** — `worker/ai_thumbnail.py` asks the image model to render `"{headline}"` pixels directly. |
| **9.4** | Export Tab UI & Visual Critique | PARTIAL | 7 | 7 | Generated `thumb_ai_1.jpg` is visually `9/10`; **however Export UI lacks a dedicated AI Studio Cover card with `9:16 / 16:9` selector, dedicated headline input, and separate AI `.jpg` download**. |
| **10.1** | Watermark PNG Asset Quality | PARTIAL | 7 | 9 | `172×54` PNG at `assets/branding/clipu_watermark.png` is razor-sharp, **but `assets/watermark/clipu_watermark.png` and `frontend/public/clipu-watermark.png` do NOT exist**. |
| **10.2** | Single-Pass FFmpeg & Hook-Bar Collision | FAIL | 4 | 2 | **P0/P1 DOUBLE WATERMARK BUG:** Free-tier bake composites `clipu_watermark.png` (`x=W-w-36:y=135`, zero hook-bar shift) **AND** still burns legacy `.ass` `"Made with Clipu"` text directly below it (`watermark_free_frame.png`). |
| **10.3** | Server Enforcement & WYSIWYG Parity | PARTIAL | 6 | 3 | Server enforces Free watermark on `POST /bake` and Paid omits it 100%, **but interactive stage preview renders ZERO Free-tier watermark badge** and Free render suffers the double watermark. |
| **11.1** | Global Mobile Foundations (`390×844` / `360×800`) | PARTIAL | 6 | 5 | Zero `documentElement` overflow and 0 console/hydration errors; **however `/brand-kit` is 404, ALL text/select inputs are `12–14px` (`<16px` iOS auto-zoom), and `11–41+` targets per route are `<44×44px`**. |
| **11.2** | Mobile Landing, Dashboard, Billing & Brand Kit | PARTIAL | 6 | 5 | `/dashboard` lacks template horizontal snap-scroll (`5082px–5318px` tall); `/billing` ledger overflows (`436px` `<table>`); `/brand-kit` is `404`. |
| **11.3** | Mobile `/jobs/[id]` Processing Studio | PARTIAL | 5 | 4 | Centered 9:16 stage + `touch-action: none` drag (`verticalScrollDelta=0`) work; **however 5-tab bottom tool dock, Clip Switcher sheet, and `44px` scrubber are MISSING**, and `/clips/[clipId]` renders invisible white-on-cream `<h1>` text. |
| **11.4** | Desktop Preservation Check (`1440×900`) | PASS | 9 | 8 | Warm Studio Craft desktop layout intact; minor defect on `/clips/[clipId]` sub-route (`text-white` dark-theme leftovers). |

---

## 3. Visual, Media & `ffprobe` Output Audit

### `ffprobe` Measurements
| Artifact | Resolution / PixFmt / Color Range | Audio | Frames / Duration | Notes |
| --- | --- | --- | --- | --- |
| `job_fb22ec0afe/clips/clp_01/rendered.mp4` (Paid) | `1080×1920`, `yuvj420p`, **`pc`** | `aac 48000Hz` | `470` / `15.69s` | **Defect:** Paid path omits `scale=out_range=tv`, emitting deprecated `yuvj420p`. |
| `qa_artifacts/watermark_free_rendered.mp4` (Free) | `1080×1920`, `yuv420p`, `tv` | `aac 48000Hz` | `470` / `15.69s` | Clean `tv` range via `_apply_png_watermark_overlay` `is_wm=True`, **but double watermarked**. |
| `job_fb22ec0afe/clips/clp_01/stacked_depth_proxy.mp4` | **`360×1280`**, `yuvj420p`, `pc` | `aac 48000Hz` | `15.69s` | Audio present; **360×1280 instead of 540×1920**. |
| `love_marriage_ya_arranged_clean.mp4` (NLE) | `1080×1920`, `yuv420p`, `tv` | `aac 48000Hz` | **`470`** / `15.682s` | Zero text/watermark. |
| `love_marriage_ya_arranged_luma_matte.mp4` (NLE) | `1080×1920`, `yuvj420p`, **`pc`** | None (`-an`) | **`470`** / `15.667s` | Exact `470`-frame match to `_clean.mp4` (`color_range: pc`). |
| `job_e52de072a2/clips/clp_01/rendered.mp4` (SPLIT) | `1080×1920`, `yuvj420p`, `pc` | `aac 48000Hz` | `460` / `15.338s` | Valid media; visual text overflow bug. |
| `job_e863d513a4/source/t2agbDpHb4I.mp4` (YT Source) | `1920×1080` | — | — | Confirmed `<= 1080p` download cap. |

### Visual Inspection Critique (`qa_artifacts/`)
1. **Rendered Video Frames (`job_a_clp_01_frame1.png`, `frame2.png`, `frame3.png`):**
   - MODNet matting around the speaker's head/ears on `frame1.png` is crisp with zero haloing; `desi_podcast_pill` translucent capsule, Noto `heart.png` emoji overlay, and `y=1270` progress bar align cleanly inside 2026 safe zones.
   - **Issues:** `"LOVE OR"` at `y=480` is heavily occluded behind the speaker's head (only `"L"` and `"OR"` peek out); `HookBar` (`"Love marriage or arranged marriage?"`) is **missing** from the baked frame despite being enabled; Whisper misheard `"arranged marriage"` as `"in marriage?"` and `"DOING PARENTS"`.
2. **Free vs. Paid Watermark (`watermark_free_frame.png` vs `watermark_paid_frame.png`):**
   - `assets/branding/clipu_watermark.png` (`172×54`) is sharp, high-contrast, and well-proportioned.
   - **Severe Defect:** `watermark_free_frame.png` displays **BOTH** the `[▶] CLIPU` PNG badge at top-right **AND** `"Made with Clipu"` ASS text right beneath it. `watermark_paid_frame.png` is 100% watermark-free.
3. **2-Speaker `SPLIT` Fallback (`job_b_split_frame.png`):**
   - **Severe Defect:** Even though `depth_applied=False` (`non_portrait_layout`), `depth_hero.ass` rendered `"KEY HIGHLIGHT"` at `240px` across the foreground (`"Y HIGHLIG"` clipped off both left & right edges right over the top speaker). `ProgressBar` at `y=1270` crosses the bottom speaker's forehead.
4. **Clean Thumbnail vs. AI Studio Cover (`job_a_clp_01_thumb_clean.jpg` vs `job_a_clp_01_thumb_ai_1.jpg`):**
   - `thumbnail_clean.jpg` has zero burned-in Clipu captions/watermarks (raw source had baked horizontal video subtitles `"NCE : TOH KARNA PAD RHA H"`).
   - `job_a_clp_01_thumb_ai_1.jpg` (`meta/muse-image-2`, `$0.01`) is **9/10 click-worthy studio quality**: preserved speaker facial likeness, added warm bokeh/rim light, cleaned bottom subtitle, and rendered bold `"SHAADI JOKES"` typography cleanly inside safe vertical bounds.
5. **Desktop & Mobile Screenshots (`step_12_shot_1_dashboard_1440x900.png`, `step_14_shot_1_dashboard_390x844.png`, `step_10_shot_1_billing_390x844.png`, `step_18_shot_1_job_desktop_1440x900.png`, `step_24_shot_1_job_mobile_390x844.png`, `final_step_39.png`):**
   - Warm Studio Craft palette renders cleanly with 0 console/hydration errors.
   - Visible defects in screenshots: `Export QualityClean HD (No Watermark)` zero-gap collision on mobile `/billing`; black initial `0:00` WebGL canvas & truncated `"Foreground is split a"` director summary on `/jobs/[id]` desktop; double-numbered `1/ 1/` X Thread in Episode Pack; missing 5-tab mobile dock & scrubber on `/jobs/[id]` mobile.

---

## 4. Log & Browser Telemetry Analysis

- **`qa_logs/backend_qa.log`:**
  - **0 unhandled Python tracebacks / 5xx errors.**
  - Expected `404` on `/api/autopilot/config` (personal autopilot gated off) and `422` on malformed font upload test.
  - Repeated MediaPipe TFLite C++ stderr warnings (`inference_feedback_manager.cc:114`, `landmark_projection_calculator.cc:186`).
  - **Observability Gap:** `backend/main.py` never configures `logging.basicConfig(level=logging.INFO)`, so worker stage diagnostics (audio polish bypass/fallback, Silero VAD cut timings, 3-point language votes, matte cleanup) do NOT appear in `backend_qa.log`.
  - **Resource Spike:** `POST /api/clips/clp_01/nle-kit` spiked backend Python RSS (`WorkingSet64`) to **`5.07 GB`** and exceeded a `120s` HTTP timeout on a 22s clip. Live 11-min YouTube job (`job_e863d513a4`) held `~2.0–2.4 GB` RAM and took `>11 min` without finishing clip 1/2 render (`transcribing` alone took `247s`).
- **`qa_logs/frontend_qa.log`:** Clean Next.js 14.2.18 production startup (`Ready in 499ms`), 0 SSR runtime errors.
- **Browser Console & Network:**
  - **0 console errors, 0 unhandled promise rejections, 0 React hydration warnings, 0 WebGL errors.**
  - `GET /brand-kit` -> **404 Not Found**.
  - `GET /api/media/local/...` -> `200` / `206` (zero `401`/`403` auth errors).

---

## 5. Root-Cause Failure Breakdown (Ordered by Severity)

### P0 — Blockers (Fix Before Launch)

#### [P0-1] Free-Tier Renders Burn a Double Watermark (`watermark_free_frame.png`)
- **What broke:** Free-tier renders composite BOTH the PNG pill `[▶] CLIPU` at top-right AND legacy `.ass` `"Made with Clipu"` text directly below it, with no `hook_bar` collision shifting.
- **Evidence:** `qa_artifacts/watermark_free_frame.png`; `worker/renderer.py:132-151` (`_apply_png_watermark_overlay` uses `overlay=x=W-w-36:y=135`); `worker/captions.py` (`Style: Watermark` + `"Made with Clipu"` `Dialogue`); `frontend/public/clipu-watermark.png` missing (`0` frontend preview).
- **Root Cause:** PNG watermark overlay was added in `worker/renderer.py` without removing the older `.ass` `"Made with Clipu"` `Dialogue` event in `worker/captions.py`, and frontend preview components never rendered the badge.
- **Recommended Fix:** Remove the `.ass` `"Made with Clipu"` `Dialogue` emission from `worker/captions.py`; keep solely the PNG overlay in `worker/renderer.py`, shifting its `y` offset cleanly below/away from `hook_bar` when `hook_bar.enabled` is true; copy `clipu_watermark.png` to `frontend/public/clipu-watermark.png` and overlay it in `DepthPreviewPlayer` / `InteractiveStageOverlay` when `is_watermarked` is true.

#### [P0-2] `SPLIT` Fallback Renders Clipped `240px` `depth_hero.ass` Text Across Speakers (`job_b_split_frame.png`)
- **What broke:** On 2-speaker `SPLIT` clips (`depth_applied=False, depth_fallback_reason="non_portrait_layout"`), `depth_hero.ass` still renders `"KEY HIGHLIGHT"` at `240px` in the foreground, clipping `"Y HIGHLIG"` off both screen edges directly across the top speaker's body/face.
- **Evidence:** `qa_artifacts/job_b_split_frame.png`; `job_e52de072a2` (`depth_applied=False`); `worker/captions.py` (`generate_depth_hero_ass`).
- **Root Cause:** When `has_headroom_portrait=False` or `layout=="SPLIT"`, `promote_to_front` / fallback keeps the `240px` depth-hero style without scaling down font size (`<= 76px`) or suppressing depth hero beats when `SPLIT` layout is active.
- **Recommended Fix:** Suppress `depth_hero_beats` entirely on `SPLIT` / `non_portrait_layout` (or auto-clamp font size & wrap text within `x=120..888` when promoted to front).

#### [P0-3] `POST /api/clips/{id}/nle-kit` Synchronous HTTP Timeout & 5+ GB RAM OOM Risk
- **What broke:** Generating a Pro NLE Kit on a 22s clip ran full-clip MODNet synchronously inside the FastAPI request thread, taking **`>3 minutes`**, hitting **`5.07 GB` RAM**, and causing `httpx.ReadTimeout` at `120s`. A `60–180s` clip (`1,800–5,400` frames at `1080×1920` BGR) would require `11–33 GB` RAM and crash a 16 GB Windows machine.
- **Evidence:** `run_part2_jobs.py` `ReadTimeout` after 120s on `job_fb22ec0afe/clp_01`; `Get-Process python` observed `WorkingSet64 = 5,073,342,464` bytes; `worker/nle_export.py:248-259` (`frames_bgr = _read_video_frames_bgr(clean_mp4)`).
- **Root Cause:** `_read_video_frames_bgr` decodes the entire 1080p video into an in-memory Python list of uncompressed `1080×1920×3` NumPy arrays before chunked streaming, and `POST /nle-kit` awaits completion inline instead of enqueueing a background task.
- **Recommended Fix:** Stream/chunk frames (`cv2.VideoCapture` in windows of 32–64 frames piping directly to FFmpeg stdin), reuse `clean_reframed.mp4` when already present instead of re-rendering, and make `POST /nle-kit` return `202 Accepted` with background job polling (or reuse `depth_matte.mp4` where covered).

#### [P0-4] `/brand-kit` Route Returns HTTP `404` & No Brand Kit Management UI on `/dashboard`
- **What broke:** Navigating to `/brand-kit` returns Next.js `404 This page could not be found.`, leaving Pro custom `.ttf`/`.otf` font uploads (`POST /api/fonts`) and Brand Kit CRUD unreachable from a dedicated page and absent from `/dashboard`.
- **Evidence:** `frontend/src/app/brand-kit/` is an empty folder (0 files); `npm run build` route table omits `/brand-kit`; browser received `404`.
- **Root Cause:** Frontend `/brand-kit` `page.tsx` was never created (similarly `contact/`, `privacy/`, `refunds/`, `terms/` are empty stubs).
- **Recommended Fix:** Implement `frontend/src/app/brand-kit/page.tsx` wired to `/api/fonts` and `/api/brand-kits` with live `@font-face` preview, and add a Brand Kit selector to `/dashboard`.

---

### P1 — High Severity

#### [P1-1] Missing Mobile 5-Tab Tool Dock, Clip Switcher Sheet & Scrubber on `/jobs/[id]`
- **What broke:** On `390×844` mobile, `/jobs/[id]` renders no 5-tab bottom tool dock (`Clips | Director | Transcript | Polish | Export`), no Clip Switcher bottom sheet, no video scrubber slider (`Play` `44×16px`, `Mute` `22×22px`), and no Undo/Redo or Person Map toggle—resulting in a `4,959.6px` vertical stack.
- **Evidence:** `step_24_shot_1_job_mobile_390x844.png`; browser DOM audit on `http://localhost:3000/jobs/job_fb22ec0afe`.
- **Root Cause:** `frontend/src/app/jobs/[jobId]/page.tsx` kept stacked accordion/card sections on mobile instead of a sticky compact stage + 5-tab bottom tool dock + scrubber bar.
- **Recommended Fix:** Add a sticky 9:16 stage + 44px scrubber + 5-tab mobile tool dock (`Clips | Director | Transcript | Polish | Export`), Clip Switcher drawer, Undo/Redo stack, and `Person Map` toggle.

#### [P1-2] Global `<16px` Inputs (`iOS Auto-Zoom`) & Widespread `<44×44px` Mobile Touch Targets
- **What broke:** All text/URL/select inputs across `/login` (`14px`), `/dashboard` (`12–14px`), and `/jobs/[id]` (`12px`) are `<16px`, triggering iOS Safari auto-zoom on focus. Touch targets `<44×44px` total `11–19` on `/login`/`/billing`, `39` on `/dashboard`, and `41–299` on `/jobs/[id]`.
- **Evidence:** Browser DOM telemetry at `390×844` and `360×800` (`text-xs` / `text-sm` classes across `login`, `dashboard`, `jobs/[jobId]`, `Navbar.tsx`).
- **Root Cause:** Mobile classes reuse desktop `text-xs` (`12px`) / `text-sm` (`14px`) and compact pill heights (`21–40px`).
- **Recommended Fix:** Enforce `text-base sm:text-sm` (`>=16px` on `<640px`) on all `<input>`, `<textarea>`, `<select>`, and `min-h-[44px]` touch hit-areas on mobile interactive controls.

#### [P1-3] `HookBar` Suppressed from Baked Video Despite Being Shown Live in Canvas (WYSIWYG Mismatch)
- **What broke:** `job_fb22ec0afe/clips/clp_01` has `hook_bar.enabled=True` (`"Love marriage or arranged marriage?"`) rendered in `InteractiveStageOverlay`, **but `HookBar` `Dialogue:` is completely absent from `foreground_captions.ass` and `rendered.mp4`**.
- **Evidence:** `storage/jobs/job_fb22ec0afe/clips/clp_01/foreground_captions.ass` (lines 16, 24–42); `worker/captions.py:825` (`and not has_opening_depth`); `job_a_clp_01_frame1.png`.
- **Root Cause:** `captions.py:825` skips `HookBar` for the entire clip whenever `has_opening_depth` is True, whereas `InteractiveStageOverlay.tsx` renders `hookBar` unconditionally whenever `hookBar?.enabled` is True.
- **Recommended Fix:** Either render `HookBar` in `.ass` whenever `hook_bar.enabled` (positioning above/below depth beat or delaying start until after opening depth beat) OR reflect the exact rule in `InteractiveStageOverlay` so preview matches `rendered.mp4` 1:1.

#### [P1-4] Paid-Tier `rendered.mp4` Emits Deprecated `yuvj420p` (`color_range: pc`)
- **What broke:** Paid-tier `rendered.mp4` outputs `pix_fmt: yuvj420p`, `color_range: pc` (full range) while Free-tier outputs `yuv420p`, `tv`.
- **Evidence:** `part2c_results.json` (`watermark_paid_probe`: `yuvj420p`, `pc` vs `watermark_free_probe`: `yuv420p`, `tv`); `worker/renderer.py:142-150`.
- **Root Cause:** `_apply_png_watermark_overlay` only applies `scale=out_range=tv` inside the `if is_wm:` branch; when `is_wm=False`, full-range `depth_matte.mp4` (`pc`) causes FFmpeg to propagate `yuvj420p` (`pc`).
- **Recommended Fix:** Apply `scale=out_range=tv,format=yuv420p` in BOTH `is_wm=False` and `is_wm=True` branches of `_apply_png_watermark_overlay`.

#### [P1-5] `/jobs/[jobId]/clips/[clipId]` Sub-Route White-on-Cream Invisible Text
- **What broke:** Clip title `<h1>` and tab buttons on `/jobs/[jobId]/clips/[clipId]` use `text-white` against `#F5F2EB` / `#FCFBF8` Warm Studio Craft background, rendering invisible text.
- **Evidence:** `frontend/src/app/jobs/[jobId]/clips/[clipId]/page.tsx:357, 612-613, 623-624, 637-638, 648-649`.
- **Root Cause:** Legacy dark-theme text classes missed during the Warm Studio Craft migration.
- **Recommended Fix:** Replace `text-white` / `hover:text-white` on light surfaces with `text-[#181715]` / `hover:text-[#181715]`.

#### [P1-6] OpenRouter STT Gives Flat `1.0` Word Confidence (Breaks Red Confidence Highlighting) & 11-Min YouTube CPU Latency
- **What broke:** (a) On `job_e863d513a4` (1,138 words), `low_conf_count` was `0` (`confidence: 1.0` on every word); (b) 11-min YT job spent `247s` in Stage 2 because `detect_language_3point` loads CPU `faster-whisper large-v3-turbo`, misvoted Hinglish as `"en"`, and triggered slow CPU `wav2vec2` on `102s` + `144s` clips (`>11 min` total without completing).
- **Evidence:** `qa_artifacts/part3a_results.json` (`yt_transcript.low_conf_count: 0`); `task-4288` timings (`37.6s -> 284.4s` transcribing).
- **Root Cause:** OpenRouter `openai/whisper-large-v3-turbo` omits per-word `probability` in `verbose_json`, and `detect_language_3point` runs heavy `large-v3-turbo` on CPU even when `OPENROUTER_API_KEY` is handling STT.
- **Recommended Fix:** Surface a clear UI indicator when using cloud STT (`Confidence unavailable for cloud STT`), or use lightweight `tiny`/`base` Whisper (or `detect_language` mel-only without `.transcribe()`) for 3-point language detection on CPU.

#### [P1-7] Missing AI Thumbnail Features (`aspect_ratio`, `regenerate` Cache, Devanagari Pillow Guard & Export Card)
- **What broke:** `POST /thumbnail/ai` hardcodes `9:16` (no `16:9` option), lacks `regenerate=false` cache reuse, has no local Pillow Devanagari compositing (image model draws headline pixels directly), and Export UI lacks an `AI Studio Cover` card (`9:16`/`16:9`, headline field, `.jpg` download).
- **Evidence:** `backend/schemas.py:241-246`; `worker/ai_thumbnail.py:66-68, 218`; `frontend/src/app/jobs/[jobId]/page.tsx:1216-1234`.
- **Recommended Fix:** Add `aspect_ratio: Literal["9:16", "16:9"]` & `regenerate: bool` to `AiThumbnailGenerateRequest`, composite Devanagari text locally via Pillow on a clean AI background, and add the full AI Studio Cover card in the Export section.

#### [P1-8] `render_state` Missing & Unwired Deferred-Bake Dirty State
- **What broke:** `render_state` (`"preview_ready"` / `"baked_current"`) does not exist in backend schemas or responses; only `used_fast_bake` is returned on `POST /bake`.
- **Evidence:** Repo-wide grep for `render_state` returned 0 matches; `backend/routes.py:1539-1547`.
- **Recommended Fix:** Persist `render_state` on `ClipRecord` (`preview_ready` -> `dirty_layout` on `PATCH /text-layout` -> `baked_current` on `POST /bake`).

---

### P2 — Medium / Polish Issues

- **[P2-1] INR Micro-Pack Pricing Inversion & Mobile `/billing` Layout (`step_10_shot_1_billing_390x844.png`):** `micro_99` is `₹6.60/cr` (`₹99 / 15 cr`) vs `starter_100` `₹7.49/cr` (`₹749 / 100 cr`), violating volume discounting; mobile `/billing` has `0px` gap (`Export QualityClean HD`) and renders a clipped `435.89px` `<table>` instead of cards (`frontend/src/app/billing/page.tsx`).
- **[P2-2] `stacked_depth_proxy.mp4` Resolution (`360×1280` vs `540×1920`):** `worker/renderer.py:990` encodes `360×1280` (`360×640` halves) instead of `540×1920`.
- **[P2-3] Auto Director `reasoning_summary` Truncation (`step_18_shot_1_job_desktop_1440x900.png`):** Cut off mid-word at 320 chars (`"...Foreground is split a"`). Trim cleanly at sentence/word boundary.
- **[P2-4] Episode Pack X Thread Double Numbering (`final_step_39.png`):** Renders `1/ 1/`, `2/ 2/` because `frontend/src/app/jobs/[jobId]/page.tsx:2228` prepends `{idx + 1}/` onto LLM strings that already include `1/`.
- **[P2-5] Desktop WebGL2 Canvas Black Frame at `0:00` (`step_18_shot_1_job_desktop_1440x900.png`):** `DepthPreviewPlayer` displays black background at `0:00` before initial Play/Seek; draw first frame on `loadeddata`.
- **[P2-6] Mobile `/dashboard` Missing Template Snap-Scroll & Awkward Language Header Wrap (`step_14_shot_1_dashboard_390x844.png`):** Template cards stack vertically (`5082px–5318px` page height) instead of horizontal snap-scroll (`snap-x snap-mandatory`); `Spoken Language & Transcription` collides slightly with `Caption Script:`.
- **[P2-7] `backend/api/fonts.py` Deprecation Warnings & `422` vs `400`:** Invalid magic bytes returns `422` (`HTTP_422_UNPROCESSABLE_ENTITY`) instead of `400`, generating the 2 pytest `DeprecationWarning`s (`fonts.py:100, 160`).
- **[P2-8] Sparkle Icon Leftover (`step_12_shot_1_dashboard_1440x900.png`):** `TemplatePickerGrid.tsx:4` / Auto Director banner still displays a `Sparkles` icon.
- **[P2-9] Worker `INFO` Logs Invisible in `backend_qa.log`:** Add `logging.basicConfig(level=logging.INFO)` in `backend/main.py` so audio polish, VAD cuts, and cleanup stats log visibly.
- **[P2-10] `emoji_overlays` End Timestamp Exceeds Jump-Cut Duration:** `em_004` on `job_fb22ec0afe` ended at `16.81s` on a `15.69s` clip (`run_part2_jobs` inspection).
