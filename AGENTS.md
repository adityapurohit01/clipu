
# ClipForge — Engineering Rules & Invariants

## 1. Hardware & Compute Modes

- **Local Dev Target:** Windows 11, AMD Ryzen 7 7840U, AMD Radeon 780M iGPU (NO NVIDIA CUDA), 16 GB RAM (15.3 GB usable).
- Control compute via `COMPUTE_MODE` in `.env`:
  - `local_amd` *(default)*: ONNX Runtime (`onnxruntime-directml` with automatic fallback to `CPUExecutionProvider`), CPU PyTorch for short per-clip alignment, FFmpeg `h264_amf` with automatic runtime fallback to `libx264 -preset veryfast -crf 20`, **concurrency = 1 clip at a time** (stay under 8 GB RAM), and **10–15 FPS face detection** linearly interpolated to native FPS.
  - `modal_cuda`: CUDA execution provider, `h264_nvenc -preset p4 -cq 20`, parallel per-clip fan-out.
- NEVER require CUDA or `h264_nvenc` in local mode.

## 2. Clip-First Architecture & Unified Manifest

- **Clip-First ONLY:** Never run shot detection, face tracking, active speaker detection, or full-res decoding across an entire long-form video. Extract 16 kHz mono audio first, transcribe + select highlights first, slice ONLY winning clip intervals (with a ±5s scene-snap buffer), and run computer vision exclusively on those clips.
- **Single Unified `manifest.json`:** Stages 1–6 MUST write a versioned `manifest.json` per clip (including `arc_type`, `setup_summary`, `payoff_summary`, `boundary_adjustments`, `on_screen_hook`, `show_hook_banner`, `one_line_caption`, `yt_shorts_title`, `ig_hashtags`, `yt_hashtags`, `scraped_tags_used`, `credit_line`, `thumbnail`, `shots`, `captions`, and `audio`). Both the FFmpeg renderer and the React browser editor consume and mutate this exact schema. Never hardcode framing into throwaway FFmpeg CLI commands.

## 3. OpenRouter Model Stack & Safeguards (Single `OPENROUTER_API_KEY`)

Read `OPENROUTER_API_KEY` exclusively from `.env` (never hardcode or log it). Default slugs in `backend/config.py`:

- **STT (`auto_cheap` default):** `openai/whisper-large-v3-turbo`
- **STT (`hindi_clean`):** `openai/whisper-large-v3-turbo` with `language="hi"` forced (prevents Urdu script drift)
- **STT (`hinglish_pro`):** `deepgram/nova-3` (best for mixed Hindi+English code-switching)
- **STT (`chinese_mixed`):** `qwen/qwen3-asr-1.7b`
- **Highlight & Story-Arc Brain:** `deepseek/deepseek-v4.1-flash`
- **Layout & Bounding-Box VLM:** `qwen/qwen3.8-flash` (auto-fallback: `qwen/qwen3.5-flash-02-23`, then face-count heuristic)

Mandatory OpenRouter API rules:

1. **STT Endpoint Limits (`/api/v1/audio/transcriptions`):** Max 25 MB upload, ~60s upstream timeout, no audio URLs, no SRT/VTT, and DO NOT pass chat routing params (`order`, `allow_fallbacks`, `sort`). Always encode 16 kHz mono MP3 (`64k`), split into <=15-minute chunks (~7 MB), transcribe concurrently (max 3 workers) with `response_format="verbose_json"` + word timestamps, and stitch with chunk offsets.
2. **Qwen Bounding-Box Format:** Qwen VLMs output **`[x_min, y_min, x_max, y_max]`** (integers `0..1000`), NOT Gemini's `[y_min, x_min, y_max, x_max]`. Explicitly enforce `[x_min, y_min, x_max, y_max]` in prompts, validate `0 <= x_min < x_max <= 1000` and `0 <= y_min < y_max <= 1000`, drop boxes with width or height `< 40`, and take the **median box** across keyframes of static shots.
3. **Disable Reasoning Token Bloat:** Pass `extra_body={"reasoning": {"effort": "none"}}` and tight `max_tokens` (e.g., `600`) on `qwen/qwen3.8-flash` layout calls, and cap reasoning to `"none"` or `"low"` on `deepseek/deepseek-v4.1-flash` highlight JSON calls.

## 4. Dynamic Story- & Scene-Complete Clipping & Strict 3-Minute Hard Cap

Never force clips into rigid 30–60s boxes. Completeness always overrides target duration, subject to an unbreakable **3-minute hard limit (`HARD_MAX_CLIP_DURATION_SEC = 180.0`, `SAFE_RENDER_CEILING_SEC = 179.5`)**:

1. **Atomic Content Units:** Every clip must complete its full arc (`joke`: setup → punchline → laugh/reaction; `story`: hook → build-up → climax → wrap; `insight`/`debate`: premise → argument → takeaway; `scene`: full event → aftermath). Reject any candidate with `is_complete_arc == false` or truncated at a sliding-window edge, and instruct the LLM to target `<= 174s` (leaving headroom for tails/snaps). Trim or reject any candidate whose cumulative segment duration exceeds `179.5s`, and reject API requests with `max_duration_sec > 180.0` (HTTP 422). Treat Hindi danda (`।`) alongside `.`, `?`, `!` as sentence boundaries.
2. **Acoustic Reaction Tail:** Compute a **100 ms RMS audio energy curve** during Stage 2. Inspect up to `+4.0s` after the final spoken word; if energy stays above the ambient silence floor (laughter, applause, reaction), auto-extend `end` until energy drops for >=300 ms, then add a 300 ms tail (stopping if a new unrelated topic begins). Add 150–250 ms clean pre-roll before `start`. Clamp both adjustments so clip duration NEVER exceeds `179.5s`.
3. **Visual Scene-Cut Snapping:** Extract each winning clip with a **`±5.0s` buffer**, run Shot Boundary Detection across the buffered segment, then snap:
   - `start` to a shot cut in `[-1.5s, +0.5s]` if it does not clip the opening word.
   - `end` to a shot cut in `[-0.5s, +2.5s]` if no new unrelated spoken sentence begins before that cut and total duration stays `<= 179.5s`.
4. **Source-Scraped Metadata & Social Copy:** Clean scraped description `#hashtags` and `yt-dlp` `tags` with Unicode-safe normalization (`A-Za-z0-9` + Devanagari `\u0900-\u097F`), strip spam/cross-platform tags, generate `on_screen_hook`, `thumbnail_text` (2–4 words), `one_line_caption`, `yt_shorts_title`, and rotated 3–5 tag `ig_hashtags` (no `#shorts`/`#youtubeshorts`) and `yt_hashtags` (no `#reels`/`#instareels`).

## 5. Vision, Camera Smoothing & Audio-Visual Rendering

- **5 Shot Templates:** `TRACK` (active speaker), `SPLIT` (2 faces visible simultaneously in >=50% of sampled shot frames -> 1080x960 top + 1080x960 bottom), `SCREENCAST` (`box_2d` slide/chart top + speaker bottom), `GAMING` (facecam top + gameplay bottom), `WIDE_BLUR` (full-width over blurred backdrop).
- **5-Rule Camera Smoother (Per Shot):** (1) 3% horizontal dead zone (`STATIONARY` integer lock), (2) 50% sticky speaker hysteresis, (3) <=1.0 crop-width/sec velocity cap, (4) **Cut Snap** hard-reset on frame 0 of every shot boundary, (5) sub-pixel panning when moving + subtle 1.05x punch-in on acoustic peaks.
- **Language-Aware Alignment:** Run English `wav2vec2` ONLY when language is `"en"`. For pure Devanagari `"hi"`, use `theainerd/Wav2Vec2-large-xlsr-hindi`; for code-switched Hinglish, trust OpenRouter word timestamps so English words are not dropped.
- **Karaoke Captions (`libass` ONLY):** Never use FFmpeg `drawtext` or `subtitles`. Generate `.ass` files (2–4 words/line, cumulative `{\k<cs>}` with duration = `next_word_start - current_word_start`, ABGR colors `&HAABBGGRR`) and burn in via `-vf "ass=clip.ass:fontsdir=./assets/fonts"`.
  - **Hindi / Hinglish Captions:** Support `caption_script` = `"original"` or `"hinglish"` (1-to-1 Devanagari-to-Romanized transliteration via `deepseek/deepseek-v4.1-flash` preserving exact word timestamps). Bundle `NotoSansDevanagari-Bold.ttf` in `assets/fonts/` and auto-switch `Fontname` to `Noto Sans Devanagari` whenever Devanagari Unicode (`\u0900-\u097F`) is present so HarfBuzz shapes matras cleanly.
- **2026 Safe Zones (1080x1920):** Keep text inside `top >= 288px`, `bottom <= 1248px`, `left >= 120px`, `right <= 888px` (and left of `x = 780` for `y = 840..1260`). Pin captions at **`y = 960`** on `SPLIT` layouts and **`y = 1150`** on all others. Render the optional 3.5s `on_screen_hook` banner via `libass` (`BorderStyle=3`, `\fad(0,250)`) at `y = 820` on `SPLIT` and `y = 310` on all others.
- **FFmpeg Mastering & Zero-Overhead Thumbnails:** Single-pass `-filter_complex` with `setsar=1` before `vstack`, `-t 179.5` muxer safety guard (asserting `ffprobe` duration `<= 180.0s`), **two-pass `loudnorm`** (`I=-14:TP=-1.0:LRA=11`, explicit `-ar 48000`), and a pre-`ass=` `split=2` clean-frame tap (`fps=1`, `thumbs_raw/`) feeding the local `1080x1920` JPG thumbnail generator (`libass` text overlay inside universal 3:4 IG safe box `x: 80..1000`, `y: 240..1680`).

## 6. Verification Gate

- Every phase or refactor MUST pass local automated checks (`pytest` + `npm run build` in `frontend/`) before marking complete.
