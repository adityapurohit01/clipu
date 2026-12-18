# Clipu — Multi-Tenant AI Clipping & Creator Export Studio

**Clipu** transforms long YouTube videos, podcasts, comedy sets, and streams into post-ready **9:16 (1080x1920)** vertical Shorts and Reels with **dual 9:16 thumbnails** (Text Hook + Clean), **English / Devanagari Hindi / Hinglish** karaoke captions, and one-click **Creator Export Kits (`.zip`)**.

---

## Core Architecture

- **Multi-Tenant Credit Billing (`1 Credit = 1 Source Minute`):**
  - Pre-flight duration estimation (`POST /api/jobs/estimate`), atomic credit reservation with anti-TOCTOU server verification, automatic idempotent refunds on failures or 0-clip runs, and startup orphan recovery.
  - **Free Tier:** 30 trial credits on signup, max 15-min uploads, subtle single-pass `libass` `"Made with Clipu"` badge, 7-day retention.
  - **Paid Packs (`starter_100` $9, `creator_350` $24, `pro_1000` $59):** Clean HD exports (no watermark), max 120-min uploads, 2 concurrent jobs, 30-day retention.
- **7-Stage Clip-First AI Pipeline (`worker/`):**
  - Stage 1–2 (`ingest.py`, `transcribe.py`): Chunked 16 kHz mono MP3 transcription via OpenRouter (`openai/whisper-large-v3-turbo`, `deepgram/nova-3`, `qwen/qwen3-asr-1.7b`), `100 ms` RMS acoustic energy curves, and YouTube heatmap replay peak extraction.
  - Stage 3 (`highlights.py`): Dynamic story/joke-complete clipping (`deepseek/deepseek-v4.1-flash`, strictly clamped inside `SAFE_RENDER_CEILING_SEC = 179.5s`), YT Shorts vs IG Reels scoring, source-scraped hashtags, viral hook variants, and single contiguous segments to eliminate looping/repeats.
  - Stage 4–6 (`shots.py`, `layout_router.py`, `tracker.py`, `aligner.py`, `camera_smoother.py`): Shot boundary snapping (`±5s`), `qwen/qwen3.8-flash` 5-template framing (`TRACK`, `SPLIT`, `SCREENCAST`, `GAMING`, `WIDE_BLUR`), SCRFD/YuNet face tracking + ByteTrack, language-aware alignment, and 5-rule camera smoothing.
  - Stage 7 (`captions.py`, `renderer.py`, `thumbnail.py`): Single-pass FFmpeg `-filter_complex` with `libass` karaoke + bundled `NotoSansDevanagari-Bold.ttf` HarfBuzz shaping, `-14 LUFS` two-pass loudness mastering, `-movflags +faststart`, `-pix_fmt yuv420p`, `-ar 48000`, and zero-overhead pre-caption `1080x1920` thumbnails inside the universal 3:4 IG safe zone.
- **Storage & Creator Export Kits (`backend/storage/`, `backend/api/downloads.py`):**
  - Supports local HMAC-SHA256 signed URLs (`STORAGE_BACKEND=local`) or private Cloudflare R2 presigned URLs (`STORAGE_BACKEND=r2`).
  - Streams `ZIP_STORED` Creator Export Kits (`.zip`) containing `{slug}_clip.mp4`, `{slug}_thumbnail_text.jpg`, `{slug}_thumbnail_clean.jpg`, and `post_copy.txt`.

---

## 1. Local Windows 11 Dev Mode (Zero External Keys Required)

Run Clipu completely locally on Windows 11 (`local_amd`, SQLite, local storage, dev auth bypass, mock payments) needing only `OPENROUTER_API_KEY`:

1. Copy `.env.example` to `.env`, set `OPENROUTER_API_KEY=sk-or-v1-...`, and keep:
   ```env
   APP_ENV=development
   DEV_AUTH_BYPASS=true
   PAYMENT_PROVIDER=mock
   STORAGE_BACKEND=local
   ENABLE_PERSONAL_AUTOPILOT=false
   COMPUTE_MODE=local_amd
   ```
2. Install Python dependencies (`yt-dlp[default]` includes `yt-dlp-ejs` challenge solver):
   ```powershell
   pip install -r requirements.txt
   ```
   Optional (recommended for stronger YouTube JS challenge solving; automatically falls back to Node.js >= 20 when absent):
   ```powershell
   winget install DenoLand.Deno
   ```
   *(YouTube bot-check tip: if YouTube asks to sign in, open an **Incognito** browser window with a **spare** account, export `cookies.txt` via a Netscape cookies extension, and set `YTDLP_COOKIES_PATH=./cookies.txt` in `.env`. Never use `--cookies-from-browser chrome` on Windows because Chrome DPAPI encryption blocks `yt-dlp` cookie reads.)*
3. Fetch bundled fonts (including `Montserrat-Bold.ttf`, `Anton-Regular.ttf`, `NotoSansDevanagari-Bold.ttf`) and verify FFmpeg/ONNX:
   ```powershell
   python scripts/fetch_fonts.py
   python scripts/verify_env.py
   ```
4. Start the FastAPI backend:
   ```powershell
   uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
5. Create `frontend/.env.local` for local dev mode:
   ```env
   NEXT_PUBLIC_APP_NAME=Clipu
   NEXT_PUBLIC_API_URL=http://localhost:8000
   NEXT_PUBLIC_DEV_AUTH_BYPASS=true
   NEXT_PUBLIC_ENABLE_PERSONAL_AUTOPILOT=false
   ```
6. Install & run the Next.js frontend:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
   Visit `http://localhost:3000`. Use `/billing` -> **Instant Mock Purchase** to test upgrading from Free Watermark to Clean HD locally.

---

## 2. Production SaaS Launch Stack

Deploy Clipu with Supabase Auth & Postgres, Private Cloudflare R2, Dodo Payments, Vercel (Frontend), and a Cloud VPS/Docker worker with FFmpeg:

### A. Supabase Free Tier (Auth + Postgres)
1. Create a Supabase project and enable **Email/Password** and **Google OAuth** under **Authentication -> Providers**.
2. Add your production URL (`https://your-app.vercel.app/dashboard`) to **Authentication -> URL Configuration -> Redirect URLs**.
3. Copy **Project URL** (`SUPABASE_URL`), **Anon Key** (`SUPABASE_ANON_KEY`), optional **JWT Secret** (`SUPABASE_JWT_SECRET`), and Postgres Session Pooler URL (`DATABASE_URL=postgresql+asyncpg://postgres.<ref>:<password>@<host>:6543/postgres`).
4. Note: `init_db()` validates `APP_ENV=production` fail-closed security (`DEV_AUTH_BYPASS=true` or `PAYMENT_PROVIDER=mock` raises `RuntimeError` at startup).

### B. Private Cloudflare R2 Bucket (+ CORS + 30-Day Lifecycle)
1. Create a **private** R2 bucket named `clipu-media` (do NOT enable public `r2.dev` access; Clipu serves 1-hour presigned URLs).
2. Under **Settings -> CORS Policy**, allow browser `<video>` playback from your Vercel origin:
   ```json
   [
     {
       "AllowedOrigins": ["https://your-app.vercel.app"],
       "AllowedMethods": ["GET", "HEAD", "PUT"],
       "AllowedHeaders": ["Range", "Content-Type"],
       "ExposeHeaders": ["Content-Length", "Content-Range", "Accept-Ranges"],
       "MaxAgeSeconds": 3600
     }
   ]
   ```
3. Under **Settings -> Object Lifecycle Rules**, add a safety-net rule deleting objects under prefix `users/` after **30 days** (matching paid-tier retention alongside Clipu's daily expiry sweep).
4. Create an R2 API Token with **Object Read & Write** permissions and set `STORAGE_BACKEND=r2`, `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET=clipu-media`.

### C. Dodo Payments (Global + India MoR Credit Packs)
1. Create 3 one-time Digital Products in Dodo Payments for:
   - `starter_100` ($9 / 100 Credits)
   - `creator_350` ($24 / 350 Credits)
   - `pro_1000` ($59 / 1,000 Credits)
2. Set `PAYMENT_PROVIDER=dodo`, `DODO_ENVIRONMENT=live_mode`, `DODO_PAYMENTS_API_KEY`, and `DODO_PRODUCT_MAP={"starter_100":"pdt_...","creator_350":"pdt_...","pro_1000":"pdt_..."}`.
3. Add a Webhook endpoint pointing to `https://api.yourdomain.com/api/billing/webhooks/dodo` subscribed to `payment.succeeded`, and copy the signing secret (`whsec_...`) into `DODO_PAYMENTS_WEBHOOK_KEY`.

### D. Backend VPS / Container & Vercel Frontend
- **Backend (VPS / Fly / Railway / Render):** Ensure `ffmpeg` (with `libass` and Fontconfig/HarfBuzz) + Python 3.11+ + `assets/fonts/NotoSansDevanagari-Bold.ttf` are installed. Set `APP_ENV=production`, `DEV_AUTH_BYPASS=false`, `PAYMENT_PROVIDER=dodo`, `STORAGE_BACKEND=r2`, `FRONTEND_BASE_URL=https://your-app.vercel.app`, `CORS_ORIGINS=https://your-app.vercel.app`, plus a strong `MEDIA_SIGNING_SECRET`. Run:
  ```bash
  uvicorn backend.main:app --host 0.0.0.0 --port 8000
  ```
- **Frontend (Vercel):** Set Root Directory to `frontend` and configure env vars:
  - `NEXT_PUBLIC_APP_NAME=Clipu`
  - `NEXT_PUBLIC_API_URL=https://api.yourdomain.com`
  - `NEXT_PUBLIC_DEV_AUTH_BYPASS=false`
  - `NEXT_PUBLIC_ENABLE_PERSONAL_AUTOPILOT=false`
  - `NEXT_PUBLIC_STORAGE_BACKEND=r2`
  - `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_ANON_KEY`

---

## Optional: Modal GPU Worker (`modal_cuda`)

For NVIDIA L4 cloud acceleration (`h264_nvenc` + CUDA ONNX):
```powershell
pip install modal
modal setup
modal secret create clipforge-openrouter OPENROUTER_API_KEY=sk-or-v1-...
modal deploy modal_worker.py
```

---

## Verification Gate

```powershell
python scripts/verify_env.py
python -m pytest -v
cd frontend; npm run build
```
