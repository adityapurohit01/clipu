export const SITE_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

export const SITE_URL = (
  process.env.NEXT_PUBLIC_SITE_URL || "https://clipu.amplify.app"
).replace(/\/$/, "");

export const INDEXNOW_KEY =
  process.env.INDEXNOW_KEY || "clipu-indexnow-2027";

export const SITE_TAGLINE =
  "AI Long Video to Shorts & Reels Studio — English, Hindi & Hinglish";

export const SITE_DESCRIPTION =
  "Convert YouTube videos, podcasts, and scripts into story-complete 9:16 YouTube Shorts & Instagram Reels. Features 9 art-directed looks, English + Hindi Devanagari & Hinglish karaoke captions, dual 9:16 covers, and Premiere/Resolve NLE export kits with pay-as-you-go credits.";

export const CORE_KEYWORDS = [
  "AI YouTube Shorts generator",
  "long video to Shorts converter",
  "podcast to Instagram Reels maker",
  "Hindi Devanagari captions generator",
  "Hinglish subtitles video editor",
  "story complete AI video clipping",
  "YouTube Shorts 9:16 safe zones",
  "OpusClip alternative pay as you go",
  "Submagic alternative Hindi captions",
  "Premiere Pro vertical reel NLE kit",
  "faceless video generator",
  "Clipu Studio",
];

export const HOME_FAQS: { question: string; answer: string }[] = [
  {
    question: "How is Clipu different from OpusClip or Submagic?",
    answer:
      "Clipu clips complete stories and jokes up to 180 seconds instead of arbitrary 45-second cuts, renders native HarfBuzz Devanagari Hindi and 1-to-1 Romanized Hinglish karaoke captions, ships 9 art-directed motion-graphics looks (Aurora, Layercut, Spiral, Eclipse, Explainer, Retro, Billboard, Wine, Vox Collage), exports Premiere/Resolve NLE clean + matte kits, and uses non-expiring pay-as-you-go credits (1 credit = 1 source minute) with zero monthly lock-in.",
  },
  {
    question: "Does Clipu support Hindi Devanagari and Hinglish captions?",
    answer:
      "Yes. Clipu uses Whisper, Deepgram Nova-3 code-switched Hinglish transcription, and HarfBuzz Noto Sans Devanagari font shaping so matras never break, plus 1-to-1 Devanagari-to-Romanized Hinglish conversion synced to exact word timestamps.",
  },
  {
    question: "What comes inside a Clipu Export Kit .zip?",
    answer:
      "Every finished clip includes a 1080x1920 9:16 MP4 mastered to -14 LUFS, optional behind-head depth matte & Premiere/DaVinci NLE round-trip kit, two 9:16 thumbnails (one clean cover and one headline cover inside the 3:4 Instagram safe box), and source-scraped YouTube Shorts titles and Instagram Reels hashtags.",
  },
  {
    question: "How much does Clipu cost and what happens if a job fails?",
    answer:
      "New accounts receive 30 free signup credits (30 minutes of video clipping). Paid one-time credit packs start at $9 (100 credits), $24 (350 credits), and $59 (1,000 credits) and never expire. Credits are automatically refunded if a job fails or yields zero clips.",
  },
  {
    question: "How does Clipu enforce 2026 YouTube Shorts and Instagram Reels safe zones?",
    answer:
      "All karaoke captions, 3.5-second hook banners, and brand watermarks stay inside the 2026 1080x1920 safe zone (top >= 288px, bottom <= 1248px, left >= 120px, right <= 888px) so platform UI buttons never cover text.",
  },
];
