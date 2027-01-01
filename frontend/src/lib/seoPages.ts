export interface SeoComparisonTable {
  headers: string[];
  rows: string[][];
}

export interface SeoSection {
  heading: string;
  body: string;
  bullets?: string[];
}

export interface SeoPageSpec {
  slug: string;
  category: "use-cases" | "compare" | "guides";
  badge: string;
  title: string;
  metaDescription: string;
  keywords: string[];
  h1: string;
  directAnswer: string;
  stats: { label: string; value: string }[];
  comparisonTable?: SeoComparisonTable;
  sections: SeoSection[];
  faqs: { question: string; answer: string }[];
  ctaLabel: string;
  ctaHref: string;
}

export const USE_CASE_PAGES: SeoPageSpec[] = [
  {
    slug: "hindi-hinglish-reels-generator",
    category: "use-cases",
    badge: "Use Case • Indian & Bilingual Creators",
    title: "Hindi Devanagari & Hinglish AI Reels Generator",
    metaDescription:
      "Turn Hindi and Hinglish podcasts or YouTube videos into viral 9:16 Reels and Shorts with HarfBuzz Devanagari shaping, 1-to-1 Romanized Hinglish subtitles, and -14 LUFS mastering.",
    keywords: [
      "Hindi captions generator for Reels",
      "Hinglish subtitles AI video editor",
      "Devanagari karaoke captions YouTube Shorts",
      "Hindi podcast to Instagram Reels",
    ],
    h1: "AI Hindi & Hinglish Reels Generator with Native Devanagari Shaping",
    directAnswer:
      "Clipu converts Hindi and code-switched Hinglish YouTube videos or podcasts into 9:16 Reels and Shorts without breaking Devanagari matras. Using forced Hindi Whisper or Deepgram Nova-3 transcription, HarfBuzz Noto Sans Devanagari libass shaping, and optional 1-to-1 Romanized Hinglish output, creators get frame-accurate karaoke captions inside 2026 safe zones.",
    stats: [
      { label: "Caption Modes", value: "Devanagari + Romanized" },
      { label: "Shaping Engine", value: "HarfBuzz + libass" },
      { label: "Safe-Zone Clamp", value: "288px–1248px" },
      { label: "Audio Loudness", value: "-14 LUFS / 48 kHz" },
    ],
    comparisonTable: {
      headers: ["Capability", "Clipu Studio", "Generic Western Clip Tools"],
      rows: [
        ["Pure Devanagari (हिंदी) Rendering", "Native Noto Sans Devanagari + HarfBuzz matra shaping", "Broken ligatures / missing glyph boxes"],
        ["Hinglish Code-Switching", "Deepgram Nova-3 + 1-to-1 Romanized mode preserving timestamps", "Drops English words or hallucinates Urdu script"],
        ["Urdu Script Drift Prevention", "Forced language=\"hi\" Whisper acoustic mode", "Often drifts into Urdu script on Hindi audio"],
        ["Pricing", "30 free credits, then $9 / ₹749 one-time packs", "$15–$29/mo recurring subscription"],
      ],
    },
    sections: [
      {
        heading: "Why Standard Caption Apps Break on Hindi & Hinglish",
        body: "Most Western Shorts tools rely on Pillow bitmap text without HarfBuzz shaping or use English-only alignment models that drop Hindi words during Hinglish code-switching.",
        bullets: [
          "Clipu switches fonts automatically to Noto Sans Devanagari whenever Unicode range U+0900–U+097F appears.",
          "For mixed Hindi + English podcasts, Deepgram Nova-3 retains every English loanword cleanly.",
          "Toggle caption script between Original Devanagari and Romanized Hinglish with 1-to-1 word timing preserved.",
        ],
      },
      {
        heading: "9 Art-Directed Looks Tuned for Indian & Global Audiences",
        body: "Pick Aurora (warm amber glow), Wine (velvet virtual studio with edge light-wrap), Billboard (1.06x pace + neon behind-head words), or Layercut directly in the studio.",
      },
    ],
    faqs: [
      {
        question: "Can Clipu convert Hindi audio into Romanized Hinglish captions?",
        answer:
          "Yes. Selecting the Hinglish caption script converts Devanagari tokens 1-to-1 into natural Romanized Hinglish while preserving exact word-level karaoke timestamps.",
      },
      {
        question: "Do Hindi matras or half-letters break in Clipu exports?",
        answer:
          "No. Captions burn through libass with HarfBuzz shaping and bundled NotoSansDevanagari-Bold.ttf, ensuring complex conjuncts render cleanly.",
      },
    ],
    ctaLabel: "Generate Hindi & Hinglish Reels Free",
    ctaHref: "/signup",
  },
  {
    slug: "podcast-to-youtube-shorts",
    category: "use-cases",
    badge: "Use Case • Podcasts & Interviews",
    title: "AI Podcast to YouTube Shorts & Instagram Reels Converter",
    metaDescription:
      "Turn 60-minute video podcasts into story-complete 9:16 clips up to 180s with automatic 2-speaker SPLIT tracking, reaction tails, and Premiere/Resolve NLE export kits.",
    keywords: [
      "podcast to YouTube Shorts AI",
      "two speaker split screen Shorts maker",
      "long video to viral clips",
      "Premiere Pro AI clip export",
    ],
    h1: "Turn Long Podcasts into Story-Complete YouTube Shorts & Reels",
    directAnswer:
      "Clipu turns long-form interviews and podcasts into complete vertical clips up to 180 seconds—never cutting mid-punchline to hit a rigid 45-second box. Whenever two speakers appear on frame simultaneously, Clipu automatically engages a 1080x960 + 1080x960 SPLIT layout, adds acoustic laugh/reaction tails, and masters audio to -14 LUFS.",
    stats: [
      { label: "Max Story Arc", value: "180.0 sec" },
      { label: "Dual-Speaker Layout", value: "Auto 50/50 SPLIT" },
      { label: "Audio Mastering", value: "2-Pass -14 LUFS" },
      { label: "Export Deliverables", value: "MP4 + 2 Covers + NLE" },
    ],
    comparisonTable: {
      headers: ["Workflow Step", "Clipu Multi-Agent Pipeline", "Manual Editing / Basic Clippers"],
      rows: [
        ["Arc Selection", "Clip Scout detects setup -> payoff -> reaction tail", "Fixed 30–60s time slicing chops jokes in half"],
        ["Camera Framing", "5-rule dead-zone smoother + cut-snap + SPLIT detection", "Static center crop cuts off guests"],
        ["Pro Editor Handoff", "Separate _clean.mp4, luma depth matte, .srt & .ass", "Single baked file with burned captions"],
        ["Thumbnails & Metadata", "Dual 9:16 JPGs + YT Shorts title & IG hashtags", "Manual Canva cover & caption writing"],
      ],
    },
    sections: [
      {
        heading: "5-Rule Camera Smoothing Built for Talking Heads",
        body: "Raw face trackers jitter incessantly on slight head turns. Clipu applies a 3% dead-zone lock, 50% speaker-switch hysteresis, velocity clamping, instant cut-snap resets across scene cuts, and subtle acoustic peak punch-ins.",
      },
      {
        heading: "Zero-Rework Handoff for Premiere Pro & DaVinci Resolve",
        body: "Export any clip's Pro NLE Round-Trip Kit to receive unwatermarked clean reframed footage, a synchronized depth luma matte for behind-head typography in your timeline, and separate subtitle files.",
      },
    ],
    faqs: [
      {
        question: "How long can a podcast clip be in Clipu?",
        answer:
          "Clipu allows dynamic story-complete arcs up to a strict 180-second ceiling (179.5s render cap) so long narratives and debates finish cleanly while remaining YouTube Shorts eligible.",
      },
      {
        question: "Does Clipu preserve background applause and laughter at the end of a joke?",
        answer:
          "Yes. Stage 2 analyzes a 100ms RMS audio energy curve up to +4.0 seconds after the final spoken word and extends the tail until ambient reaction subsides.",
      },
    ],
    ctaLabel: "Clip Your First Podcast (30 Free Credits)",
    ctaHref: "/signup",
  },
  {
    slug: "faceless-ai-video-generator",
    category: "use-cases",
    badge: "Use Case • Script-to-Video & Faceless",
    title: "Faceless Script-to-Reel Video Generator (Explainer, Retro, Vox Collage)",
    metaDescription:
      "Create faceless educational explainers, 1980s retro poster shorts, and Vox-style torn-paper collage videos in 1:1, 9:16, and 16:9 directly from a topic or script.",
    keywords: [
      "faceless AI video generator",
      "Vox style collage video maker",
      "script to YouTube Shorts AI",
      "retro poster explainer video generator",
    ],
    h1: "Faceless AI Video Generator: Explainer, Retro & Vox Collage Looks",
    directAnswer:
      "Clipu generates complete faceless videos directly from a topic or script—without needing raw camera footage or slow headless browsers. Choose Explainer (gliding cream whiteboard + hand-drawn marks), Retro (16fps tactile poster cadence), or Vox Collage (torn-paper maps and dual 9:16 + 16:9 exports in one job).",
    stats: [
      { label: "Faceless Looks", value: "3 Procedural Modes" },
      { label: "Aspect Ratios", value: "9:16 • 1:1 • 16:9" },
      { label: "Script-Only Cost", value: "2–4 Fixed Credits" },
      { label: "Audio Track", value: "48 kHz Stereo AAC" },
    ],
    sections: [
      {
        heading: "Three Distinct Editorial Formats from One Script",
        body: "Unlike generic stock-B-roll slideshows, Clipu's Pure-Python procedural motion-graphics engine renders deterministic eased typography, charts, maps, and hand-drawn accents frame-by-frame in BT.709 color.",
        bullets: [
          "Explainer (2 cr): Warm cream gliding board, coral-italic emphasis, pipeline/bar diagrams, and animated trim-path underlines.",
          "Retro (2 cr): Authentic 16fps stepped film cadence inside a 30fps MP4 with sunburst/felt textures and ink-stamp slams.",
          "Vox Collage (4 cr): Exports BOTH 9:16 vertical and 16:9 widescreen simultaneously with dashed-arc travel maps and torn-paper cutouts.",
        ],
      },
    ],
    faqs: [
      {
        question: "Do I need to upload a video to use Explainer, Retro, or Vox Collage?",
        answer:
          "No. You can enter a topic or full script directly in the Studio (or attach voiceover audio) and Clipu generates a ready-to-publish rendered MP4 with a guaranteed 48 kHz stereo AAC audio track.",
      },
      {
        question: "Why does Vox Collage export both 9:16 and 16:9?",
        answer:
          "Creators publishing visual explainers often post simultaneously to YouTube Shorts/Reels (9:16) and standard YouTube (16:9), so Vox Collage renders both aspect ratios from a single job.",
      },
    ],
    ctaLabel: "Create a Faceless Reel Now",
    ctaHref: "/signup",
  },
];

export const COMPARISON_PAGES: SeoPageSpec[] = [
  {
    slug: "clipu-vs-opusclip",
    category: "compare",
    badge: "Comparison • 2026–2027",
    title: "Clipu vs OpusClip: Story-Complete Clipping, Hindi Captions & Pricing",
    metaDescription:
      "Compare Clipu vs OpusClip side-by-side: pay-as-you-go credits vs monthly lock-in, Devanagari Hindi & Hinglish captions, 9 art-directed looks, and Premiere/Resolve NLE export kits.",
    keywords: [
      "Clipu vs OpusClip",
      "OpusClip alternative",
      "OpusClip alternative pay as you go",
      "OpusClip Hindi captions alternative",
    ],
    h1: "Clipu vs OpusClip: Which AI Video Clipper Fits Creators Better?",
    directAnswer:
      "Choose Clipu over OpusClip if you want non-expiring pay-as-you-go credits ($9 one-time vs monthly plans), native Devanagari Hindi and Romanized Hinglish karaoke captions, 9 distinct virtual-studio looks (Aurora, Wine, Vox Collage, Explainer), or Premiere/DaVinci NLE matte exports. Both convert long YouTube videos into vertical Shorts.",
    stats: [
      { label: "Billing Model", value: "Pay-As-You-Go" },
      { label: "Hindi + Hinglish", value: "HarfBuzz Native" },
      { label: "Behind-Head Looks", value: "6 Depth + 3 Faceless" },
      { label: "Failed Job Policy", value: "Auto Credit Refund" },
    ],
    comparisonTable: {
      headers: ["Feature", "Clipu Studio", "OpusClip"],
      rows: [
        ["Pricing Structure", "One-time packs ($9/100 cr, $24/350 cr, $59/1000 cr) — never expires", "Monthly recurring subscription tiers"],
        ["Free Trial", "30 free credits (30 source minutes)", "Watermarked time-capped monthly trial"],
        ["Hindi & Hinglish Support", "Forced Hindi Whisper + Deepgram Hinglish + 1-to-1 Romanized mode", "General ASR without Devanagari matra/Hinglish controls"],
        ["Art-Directed Virtual Looks", "9 signature looks + Clone Creator Style DNA", "Preset caption templates + basic B-roll"],
        ["Pro NLE Export", "Separate _clean.mp4 + luma depth matte + .ass/.srt", "Limited XML export on higher tiers"],
        ["Faceless Script-Only Mode", "Built-in Explainer, Retro, and dual 9:16/16:9 Vox Collage", "Requires source video upload"],
      ],
    },
    sections: [
      {
        heading: "Where Clipu Pulls Ahead for Bilingual & Storytelling Creators",
        body: "Most automated clippers optimize only for fast English talking heads. Clipu's multi-agent editorial pipeline pairs a Showrunner orchestrator with a 2-stage Multimodal Critic to verify safe-zone legibility, protect comedic pauses, and render Hindi/English code-switching cleanly.",
      },
    ],
    faqs: [
      {
        question: "Do unused Clipu credits expire at the end of the month?",
        answer: "No. One-time Clipu credit packs never expire, and failed or zero-clip jobs automatically refund every reserved credit.",
      },
      {
        question: "Can Clipu replace an agency motion-graphics editor for behind-head text?",
        answer:
          "Yes. Looks like Aurora, Layercut, Wine, Eclipse, Spiral, and Billboard automatically extract depth mattes and composite typography behind the speaker with edge light-wrap.",
      },
    ],
    ctaLabel: "Switch with 30 Free Credits",
    ctaHref: "/signup",
  },
  {
    slug: "clipu-vs-submagic",
    category: "compare",
    badge: "Comparison • 2026–2027",
    title: "Clipu vs Submagic: Auto-Clipping + Motion Looks vs Caption-Only Tools",
    metaDescription:
      "Compare Clipu vs Submagic: long-video AI highlight curation, 5-rule active speaker framing, 9 art-directed virtual studio looks, and Devanagari/Hinglish captions.",
    keywords: [
      "Clipu vs Submagic",
      "Submagic alternative",
      "Submagic alternative with long video clipping",
      "AI Reels editor better than Submagic",
    ],
    h1: "Clipu vs Submagic: Full Long-to-Short Studio vs Caption Styling",
    directAnswer:
      "While Submagic focuses primarily on adding animated captions and B-roll to pre-cut short clips, Clipu handles the entire workflow from raw 60-minute YouTube URL to finished Shorts: multi-agent highlight curation, 2-speaker SPLIT tracking, behind-head virtual studio compositing, -14 LUFS audio mastering, and 9:16 cover thumbnails.",
    stats: [
      { label: "Max Input Length", value: "Up to 120 Min" },
      { label: "Auto Camera Tracking", value: "5-Rule + SPLIT" },
      { label: "Voice/Audio Polish", value: "2-Pass -14 LUFS" },
      { label: "Thumbnail Output", value: "Dual 9:16 JPGs" },
    ],
    comparisonTable: {
      headers: ["Workflow Capability", "Clipu Studio", "Submagic"],
      rows: [
        ["Long YouTube URL -> Clips", "Yes (full audio-first curation & story arcs up to 180s)", "Primarily built for pre-trimmed short clips"],
        ["Dual-Speaker SPLIT Reframing", "Automatic 50/50 SPLIT + 5-rule smoother", "Limited compared to full 16:9 podcast reframers"],
        ["Behind-Head Virtual Studio", "4-layer compositor with edge light-wrap (MODNet / BiRefNet)", "Standard foreground caption overlays"],
        ["Devanagari & Hinglish", "HarfBuzz Noto Sans Devanagari + 1-to-1 Hinglish", "Basic regional font fallback"],
        ["Pricing", "Non-expiring credit packs starting at $9", "Monthly recurring plans"],
      ],
    },
    sections: [
      {
        heading: "Stop Paying Twice for a Clipper + a Caption Stylist",
        body: "Instead of clipping in one app, adding captions in Submagic, and writing titles/thumbnails elsewhere, Clipu outputs the finished 1080x1920 MP4, two 9:16 thumbnails, and copy-ready hashtags in one Export Kit zip.",
      },
    ],
    faqs: [
      {
        question: "Can I still drag and customize captions manually like a timeline editor?",
        answer:
          "Yes. Clipu provides an interactive browser Studio with WebGL2 depth preview, drag/scale caption positioning, transcript word editing, and 1-click HD baking.",
      },
    ],
    ctaLabel: "Try Clipu Studio Free",
    ctaHref: "/signup",
  },
];

export const GUIDE_PAGES: SeoPageSpec[] = [
  {
    slug: "youtube-shorts-instagram-reels-safe-zones-2026",
    category: "guides",
    badge: "Reference Guide • Updated 2026–2027",
    title: "YouTube Shorts & Instagram Reels Safe Zones Guide (2026 Exact Pixels)",
    metaDescription:
      "Exact 1080x1920 pixel safe zones for YouTube Shorts, Instagram Reels, and 3:4 profile grid thumbnails so captions, hooks, and watermarks never get cropped by platform UI.",
    keywords: [
      "YouTube Shorts safe zone pixels 2026",
      "Instagram Reels safe zone 1080x1920",
      "Reels 3:4 cover thumbnail safe box",
      "vertical video caption placement guide",
    ],
    h1: "2026 YouTube Shorts & Instagram Reels Safe Zones (Exact 1080×1920 Pixel Spec)",
    directAnswer:
      "To keep text completely visible across both YouTube Shorts and Instagram Reels in 2026 on a 1080×1920 canvas, keep captions inside top >= 288px, bottom <= 1248px, left >= 120px, and right <= 888px (leaving x > 780 clear between y = 840–1260 for side action buttons). Keep 9:16 feed covers inside x: 80–1000 and y: 240–1680 for 3:4 grid crops.",
    stats: [
      { label: "Canvas Size", value: "1080 × 1920 px" },
      { label: "Caption Safe Box", value: "y: 288–1248 px" },
      { label: "Right Margin Clear", value: "x <= 888 px (780 lower)" },
      { label: "3:4 Grid Cover Box", value: "x: 80–1000, y: 240–1680" },
    ],
    comparisonTable: {
      headers: ["Overlay Element", "Single-Speaker Position", "SPLIT Screen Position", "Why"],
      rows: [
        ["Karaoke Captions", "Centered at y = 1150px", "Pinned at seam y = 960px", "Avoids bottom description & right-side like/comment icons"],
        ["3.5s Hook Bar", "y = 310px (below top nav)", "y = 820px (just above seam)", "Keeps Speaker A eyes/mouth completely unobstructed"],
        ["Brand Watermark / #Ad", "Top-left / safe top band (>=120px)", "Inside canvas_safe_rect", "Prevents status bar or Search button overlap"],
        ["9:16 -> 3:4 Profile Cover", "x: 80..1000, y: 240..1680", "x: 80..1000, y: 240..1680", "Instagram crops 9:16 covers to 3:4 on creator profile grids"],
      ],
    },
    sections: [
      {
        heading: "How Clipu Automates Safe-Zone & Multimodal Critic Verification",
        body: "Clipu's Showrunner deterministically clamps all text layers using dynamic canvas_safe_rect(width, height) math across 9:16, 1:1, and 16:9, and Critic Pass B audits 5 rendered preview frames via VLM to auto-nudge any caption overlapping a face or UI chrome.",
      },
    ],
    faqs: [
      {
        question: "Why do captions placed at y=1450px get covered on Instagram Reels and YouTube Shorts?",
        answer:
          "Both platforms stack creator handles, captions, audio tickers, and CTA banners across the bottom 35% of 1080x1920 screens. Staying above y=1248px prevents overlap across mobile aspect ratios.",
      },
    ],
    ctaLabel: "Auto-Render in 2026 Safe Zones",
    ctaHref: "/signup",
  },
];

export const ALL_SEO_PAGES: SeoPageSpec[] = [
  ...USE_CASE_PAGES,
  ...COMPARISON_PAGES,
  ...GUIDE_PAGES,
];

export function findSeoPage(
  category: SeoPageSpec["category"],
  slug: string
): SeoPageSpec | undefined {
  return ALL_SEO_PAGES.find((p) => p.category === category && p.slug === slug);
}
