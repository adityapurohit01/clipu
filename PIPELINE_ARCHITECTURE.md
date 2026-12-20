# Clipu — Complete Pipeline Architecture & Timing Estimates

End-to-end flow from submitting a video to interactive text dragging, live WebGL2 compositing, deferred HD baking, and exports.

---

## Complete Flow Graph (Pure Text / Markdown)

```text
[0] Submit URL or Upload File ──▶ POST /api/jobs (~0.2s)
      • Validates plan limits & max clip cap (<=180s), reserves credits, enqueues job
      │
      ▼
[1] Media Ingestion ──▶ worker/ingest.py (Local ~10-45s | GPU ~10-30s)
      • yt-dlp download (or load upload), ffprobe stream probe, YouTube retention heatmap
      • Extract 16 kHz mono MP3 (64k) for speech transcription
      │
      ▼
[2] Chunked STT + RMS Audio Curve ──▶ worker/transcribe.py (Local ~15-35s | GPU ~10-25s)
      • Splits MP3 into <=15 min chunks, transcribes via Whisper-v3 / Nova-3 Hi (auto Hinglish fallback)
      • Builds 100 ms RMS audio energy curve for laughter/applause/reaction peaks
      │
      ▼
[3a] Highlight Curation & Episode Pack ──▶ worker/highlights.py (DeepSeek-v4.1, ~15-30s)
      • Selects complete story/joke/debate arcs (<=174s) with acoustic reaction tails + pre-roll
      • Generates on-screen hooks, thumbnail titles, IG/YT captions, hashtags & Episode Pack
      │
      ▼
[3b] Clip-First Scene-Snapped Slicing ──▶ worker/highlights.py (~5-15s per clip)
      • Cuts ONLY winning intervals (±5s buffer) into source_clip.mp4 (never scans full source video)
      │
      ▼
[4..7] Per-Clip Pipeline Fan-Out ──▶ worker/pipeline.py
      │  (local_amd = 1 clip worker at a time | modal_cuda = 3-6 concurrent clip workers)
      │
      ├──▶ 4a. Audio Polish & Silero VAD Jump-Cuts (~2-8s/clip)
      │        • Voice cleanup / dereverb + cuts long dead pauses, remaps word & beat timestamps
      │
      ├──▶ 4b. Shot Boundary Detection (~3-12s/clip)
      │        • PySceneDetect finds internal camera cuts inside source_clip.mp4
      │
      ├──▶ 5.  VLM Shot Layout Routing ──▶ Qwen-3.8-Flash (~3-6s/clip)
      │        • Routes each shot: TRACK / SPLIT / SCREENCAST / GAMING / WIDE_BLUR ([x_min..y_max])
      │
      ├──▶ 6a. Face & Active Speaker Tracking (Local ~5-20s | GPU batch=16 ~1-3s)
      │        • SCRFD ONNX + MediaPipe landmarks sampled at 10-15 FPS, tracks active speaker & headroom
      │
      ├──▶ 6b. Word Alignment & Hinglish Transliteration (~1-5s/clip)
      │        • Language-aware alignment (wav2vec2 / XLSR-Hindi / Hinglish word timings)
      │
      ├──▶ 6c. 5-Rule Camera Smoother (~0.2s)
      │        • 3% dead zone, 50% hysteresis, <=1.0x pan velocity cap, cut-snap resets, 1.05x punch-ins
      │
      ├──▶ 6d. Auto Director + Smart Spatial Layout (~2-5s/clip)
      │        • Assigns hook/body/climax caption styles, Person Map zones, HookBar & depth beats
      │
      ├──▶ 7a. Clean 9:16 Base Reframe ──▶ clean_reframed.mp4 + Optional B-Roll (Local ~8-25s | NVENC ~3-8s)
      │
      ├──▶ 7b. Streaming Portrait Depth Matting ──▶ depth_matte.mp4 + stacked_depth_proxy.mp4
      │        ├── Hero Words Only (3-6s bursts)  : Local MODNet ~20-60s | GPU ~2-5s
      │        ├── Full Behind (100% of frames)   : Local MODNet ~10-20m | GPU L4 BiRefNet ~2-4m
      │        └── Front Only / Non-Depth         : Skipped (0s)
      │
      ├──▶ 7c. Single-Pass FFmpeg Master + libass + 3 Thumbnails (Local ~10-35s | NVENC ~3-10s)
      │        • Depth alpha composite + libass karaoke captions + Noto Emoji + HookBar + 2-pass loudnorm (-14 LUFS)
      │
      └──▶ 7d. Optional Upfront Pro NLE Kit (Local ~1-5m | GPU ~15-45s if enabled at submit)
               • Exports .otio, Premiere XML, FCPXML, .srt/.ass & luma matte
      │
      ▼
[DB] Commit ClipRecord & Manifest ──▶ status="completed" (~0.2s)
      │
      ▼
═══════════════════════════════════════════════════════════════════════════════
  INTERACTIVE BROWSER STUDIO (Real-Time Client Editing & Fast Deferred Baking)
═══════════════════════════════════════════════════════════════════════════════
      │
      ├──▶ Live Stage Rendering (60fps, 0ms drag latency)
      │      • Pre-bake / dirty_layout : WebGL2 Depth Shader (stacked_depth_proxy.mp4) + InteractiveStageOverlay
      │      • After bake (baked_current): Switches 1:1 to mastered rendered.mp4 (?rv= cache-busted)
      │
      ├──▶ Client Edits & Autosave (350ms debounce ──▶ PATCH /text-layout ~0.05s)
      │      • Drag Foreground Captions, Depth Beats, HookBar, Noto Color Emojis (x: 80..1000, y: 180..1680)
      │      • Center & SPLIT seam-band snap guides, 30-step Undo/Redo (Ctrl+Z), Person Map, 2026 Safe Zones
      │
      └──▶ Final Re-Render / Export Actions
             ├── Move Text / HookBar / Emoji / B-Roll / FX ──▶ POST /bake (Re-Bake Edits Fast)
             │     └─ Reuses clean_reframed.mp4 + depth_matte.mp4: 0s re-matting! (Local ~8-25s | NVENC ~2-6s)
             ├── Move Depth Beat to New Timestamp ──────────▶ POST /bake (Incremental Matte ~15-35s | GPU ~4-10s)
             ├── Edit Words / Strike-to-Cut / Sliders / Style ▶ PATCH /manifest or POST /rerender (Local ~15-45s+ | NVENC ~5-15s)
             ├── AI Studio Cover (9:16 or 16:9) ────────────▶ POST /thumbnail/ai (~5-12s, cached on aspect switch)
             └── Pro NLE Kit (.zip) ────────────────────────▶ POST /nle-kit + poll /nle-kit/status every 2s (~15-90s)
```

---

## Stage-by-Stage Time Breakdown (Single Clip vs Full 5-Clip ~15m Video)

### 1. Whole-Video Stages (Run Once per Video)

| Stage | Operation | Module / Model | Local (`local_amd`) | GPU (`modal_cuda`) |
|---|---|---|---|---|
| **0. Submit** | Credit reserve & queue job | `POST /api/jobs`, `backend/job_runner.py` | ~0.2s | ~0.2s |
| **1. Ingest** | Download + probe + 16 kHz mono MP3 + heatmap | `worker/ingest.py` (`yt-dlp`, `ffmpeg`) | ~10–45s | ~10–30s *(network-bound)* |
| **2. STT & Audio Curve** | `<=15m` chunks STT + 100 ms RMS curve | `worker/transcribe.py` (`Whisper-v3` / `Nova-3`) | ~15–35s | ~10–25s |
| **3a. Highlights & Pack** | Story-complete arcs + reaction tails + social copy + Episode Pack | `worker/highlights.py` (`DeepSeek-v4.1`) | ~15–30s | ~15–30s *(API-bound)* |
| **3b. Clip Slicing** | Scene-snapped cuts (`±5s` buffer) to `source_clip.mp4` | `worker/highlights.py` | ~5–15s / clip | ~2–5s / clip |

### 2. Per-Clip AI, Vision, Matting & Rendering (Stages 4–7)

| Step | Operation | Module / Model | Local (`local_amd`, 1 worker) | GPU (`modal_cuda`, 3–6 workers) |
|---|---|---|---|---|
| **Audio Polish + VAD** | Dereverb/polish + Silero VAD jump-cuts + timestamp remap | `worker/audio_polish.py`, `worker/jumpcut.py` | ~2–8s / clip | ~1–4s / clip |
| **Shot Cuts (SBD)** | Detect shot boundaries inside clip | `worker/shots.py` (`PySceneDetect`) | ~3–12s / clip | ~1–5s / clip |
| **VLM Layout** | `TRACK` / `SPLIT` / `SCREENCAST` / `GAMING` / `WIDE_BLUR` | `worker/layout_router.py` (`Qwen-3.8-Flash`) | ~3–6s / clip | ~3–6s / clip *(API-bound)* |
| **Speaker Tracking** | 10–15 FPS face & active speaker tracking | `worker/tracker.py` (`SCRFD ONNX`) | ~5–20s / clip | ~1–3s / clip (`batch=16`) |
| **Word Alignment** | Language-aware alignment + optional Hinglish script | `worker/aligner.py`, `worker/captions.py` | ~1–5s / clip | ~0.5–2s / clip |
| **Camera Smoother** | 5-rule pan/hysteresis/cut-snap solver | `worker/camera_smoother.py` | ~0.2s / clip | ~0.1s / clip |
| **Director & Layout** | Template segments + Person Map + HookBar placement | `worker/director.py`, `worker/spatial_layout.py` | ~2–5s / clip | ~2–4s / clip |
| **Clean Reframe** | Render `clean_reframed.mp4` + fetch stock B-roll | `worker/renderer.py`, `worker/broll.py` | ~8–25s / clip | ~3–8s / clip (`h264_nvenc`) |
| **Depth Matte (`Hero Only`)** | Selective 3–6s bursts via streaming matte pipe | `worker/matting.py`, `worker/renderer.py` | ~20–60s / clip (`MODNet`) | ~2–5s / clip (`BiRefNet`/`MODNet`) |
| **Depth Matte (`Full Behind`)** | Matting on 100% of frames (`~90s` clip) | `worker/matting.py`, `worker/renderer.py` | ~10–20 min / clip | ~2–4 min / clip (`L4 BiRefNet`) |
| **Final Master & Thumbs** | `libass` captions + Noto Emoji + 2-pass `loudnorm` + 3 JPGs | `worker/renderer.py`, `worker/thumbnail.py` | ~10–35s / clip | ~3–10s / clip (`h264_nvenc`) |
| **Upfront NLE Kit (Optional)** | `.otio`, Premiere XML, FCPXML, `.srt/.ass`, luma matte | `worker/nle_export.py` | ~1–5 min / clip | ~15–45s / clip |

### 3. End-to-End Total Time Summary (5 Clips from ~15m Video)

| Mode Preset | Local Laptop (`local_amd`, Ryzen 7 7840U / 16 GB) | NVIDIA RTX 3060/4070 (`12 GB`, 3 workers) | NVIDIA L4 / RTX 4090 (`24 GB`, 4–6 workers) |
|---|---|---|---|
| **Standard (`Hero Words Only`, no upfront NLE)** | **~4 – 8 min** | **~2 – 3 min** | **~1.5 – 2.5 min** |
| **Max Pro (`Full Behind` + upfront NLE Kit, 5 long clips)** | **~60 – 90+ min** | **~8 – 15 min** | **~4 – 8 min** (`BiRefNet`) / **~2.5 – 4 min** (`MODNet` CUDA) |

---

## Interactive Browser Studio Actions & Re-Render Timings

| Studio Action | What Happens Under the Hood | Endpoint | Local Est. Time | GPU Est. Time |
|---|---|---|---|---|
| **Drag Text / HookBar / Emoji / Depth Beat** | Live WebGL2 composite + React pointer drag, 30-step Undo/Redo, 350ms autosave | `PATCH /api/clips/{ref}/text-layout` | Instant (`0ms` UI, `~50ms` save) | Instant (`0ms` UI) |
| **Re-Bake Edits — Fast** *(position, scale, HookBar, emoji, B-roll, FX)* | Masters over retained `clean_reframed.mp4` + cached `depth_matte.mp4` (`0s` re-matting) | `POST /api/clips/{ref}/bake` | **~8–25s** | **~2–6s** |
| **Re-Bake After Moving Depth Beat Time** | Incrementally re-mats only newly uncovered time interval, then fast-bakes | `POST /api/clips/{ref}/bake` | **~15–35s** | **~4–10s** |
| **Edit Transcript / Strike-to-Cut / Template / Depth Sliders** | Re-renders clip from `source_clip.mp4` & updated `manifest.json` | `PATCH /manifest` or `POST /rerender` | **~15–45s+** (`Hero`) | **~5–15s** (`NVENC`) |
| **AI Studio Cover (`9:16` / `16:9`)** | OpenRouter image generation + headline overlay | `POST /api/clips/{id}/thumbnail/ai` | **~5–12s** | **~5–12s** |
| **Pro NLE Kit (`.zip`)** | Async background ZIP builder polled every 2s | `POST /nle-kit` -> `GET /nle-kit/status` | **~15–90s** | **~10–25s** |
