import Link from "next/link";
import {
  ArrowRight,
  Check,
  FileArchive,
  Film,
  Image as ImageIcon,
  Languages,
  Scissors,
  Sliders,
} from "lucide-react";
import { BeforeAfterCompare } from "@/components/BeforeAfterCompare";
import {
  AuthenticatedHomeRedirect,
  PricingSectionClient,
} from "@/components/LandingClientShell";
import { StructuredData } from "@/components/StructuredData";
import { AGENT_MASCOTS, getLookMascotSrc } from "@/lib/mascots";
import { ALL_SEO_PAGES } from "@/lib/seoPages";
import {
  HOME_FAQS,
  SITE_DESCRIPTION,
  SITE_NAME,
  SITE_URL,
} from "@/lib/site";
import { CreditPack } from "@/types/manifest";

const FALLBACK_PACKS: CreditPack[] = [
  {
    code: "starter_100",
    name: "Starter Pack",
    tier_name: "starter",
    credits: 100,
    display_price: "$9",
    display_price_inr: "₹749",
    amount_minor: 900,
    currency: "USD",
    features: [
      "100 minutes of video clipping",
      "No Clipu watermark (Clean 1080p HD)",
      "Up to 120-min source videos",
      "30-day Export Kit cloud retention",
    ],
  },
  {
    code: "creator_350",
    name: "Creator Pack",
    tier_name: "creator",
    credits: 350,
    display_price: "$24",
    display_price_inr: "₹1,999",
    amount_minor: 2400,
    currency: "USD",
    badge: "Best Value",
    features: [
      "350 minutes of video clipping",
      "No Clipu watermark (Clean 1080p HD)",
      "Hindi, Hinglish & English karaoke captions",
      "Dual 9:16 covers + .zip Export Kits",
    ],
  },
  {
    code: "pro_1000",
    name: "Pro Pack",
    tier_name: "pro",
    credits: 1000,
    display_price: "$59",
    display_price_inr: "₹4,999",
    amount_minor: 5900,
    currency: "USD",
    features: [
      "1,000 minutes of video clipping",
      "Priority GPU render queue",
      "2 concurrent jobs • 120-min max videos",
      "Credits never expire",
    ],
  },
];

export default function LandingPage() {
  const jsonLdGraph = {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Organization",
        "@id": `${SITE_URL}/#organization`,
        name: SITE_NAME,
        url: SITE_URL,
        logo: `${SITE_URL}/icon.png`,
        description: SITE_DESCRIPTION,
      },
      {
        "@type": "WebSite",
        "@id": `${SITE_URL}/#website`,
        url: SITE_URL,
        name: `${SITE_NAME} Studio`,
        publisher: { "@id": `${SITE_URL}/#organization` },
      },
      {
        "@type": "SoftwareApplication",
        "@id": `${SITE_URL}/#app`,
        name: `${SITE_NAME} AI Video Clipping Studio`,
        applicationCategory: "MultimediaApplication",
        operatingSystem: "Web",
        url: SITE_URL,
        description: SITE_DESCRIPTION,
        featureList: [
          "Story-complete AI video clipping up to 180 seconds",
          "English, Hindi Devanagari (HarfBuzz) and 1-to-1 Romanized Hinglish karaoke captions",
          "9 Art-Directed Motion-Graphics Looks (Aurora, Layercut, Spiral, Eclipse, Explainer, Retro, Billboard, Wine, Vox Collage)",
          "Two-speaker SPLIT layout framing and -14 LUFS audio mastering",
          "Premiere Pro & DaVinci Resolve NLE clean + depth matte exports",
        ],
        offers: [
          {
            "@type": "Offer",
            name: "Free Signup Trial (30 Credits)",
            price: "0",
            priceCurrency: "USD",
          },
          {
            "@type": "Offer",
            name: "Starter Pack (100 Credits)",
            price: "9",
            priceCurrency: "USD",
          },
          {
            "@type": "Offer",
            name: "Creator Pack (350 Credits)",
            price: "24",
            priceCurrency: "USD",
          },
          {
            "@type": "Offer",
            name: "Pro Pack (1,000 Credits)",
            price: "59",
            priceCurrency: "USD",
          },
        ],
      },
      {
        "@type": "HowTo",
        name: "How to Turn a Long YouTube Video into Ready-to-Post Shorts & Reels",
        step: [
          {
            "@type": "HowToStep",
            position: 1,
            name: "Paste a YouTube link, upload an MP4, or enter a script",
            text: "Choose English, forced Hindi Devanagari, or Hinglish transcription and select one of 9 art-directed looks.",
          },
          {
            "@type": "HowToStep",
            position: 2,
            name: "Multi-agent editorial pipeline frames & styles each story arc",
            text: "Clip Scout detects complete stories up to 180 seconds, tracks speakers into SPLIT or TRACK crops, adds behind-head motion graphics, and masters audio to -14 LUFS.",
          },
          {
            "@type": "HowToStep",
            position: 3,
            name: "Download your 9:16 Export Kit",
            text: "Export the 1080x1920 MP4, clean & headline 9:16 thumbnails, Shorts/Reels hashtags, or Premiere/Resolve NLE kits.",
          },
        ],
      },
      {
        "@type": "FAQPage",
        mainEntity: HOME_FAQS.map((faq) => ({
          "@type": "Question",
          name: faq.question,
          acceptedAnswer: {
            "@type": "Answer",
            text: faq.answer,
          },
        })),
      },
    ],
  };

  return (
    <div className="mx-auto max-w-6xl space-y-14 sm:space-y-20 px-4 pt-6 sm:pt-10 pb-20 sm:px-6">
      <StructuredData data={jsonLdGraph} />
      <AuthenticatedHomeRedirect />

      {/* Editorial Hero */}
      <section className="grid items-center gap-8 sm:gap-10 lg:grid-cols-12">
        <div className="space-y-5 sm:space-y-6 lg:col-span-7">
          <div className="clay-pill inline-flex max-w-full px-3 py-1.5 text-[11px] sm:text-xs font-medium text-[#5E5A53]">
            <span className="h-2 w-2 shrink-0 rounded-full bg-[#168457]" />
            <span className="truncate">English, Hindi &amp; Hinglish • 1 credit = 1 min</span>
          </div>

          <h1 className="font-display text-[32px] font-extrabold leading-[1.08] text-[#181715] sm:text-6xl">
            Turn long videos into ready-to-post{" "}
            <span className="text-[#E54826]">Shorts &amp; Reels.</span>
          </h1>

          <p className="max-w-xl text-base leading-relaxed text-[#5E5A53] sm:text-lg">
            Drop a YouTube link or MP4 podcast. Clipu cuts story-complete vertical
            9:16 clips under 3 minutes with active speaker framing, Devanagari or
            Hinglish karaoke captions, dual 9:16 covers, and copy-ready hashtags.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              href="/signup"
              className="clay-button clay-button-rec px-6 py-3.5 text-sm font-semibold"
            >
              <span>Claim 30 Free Credits</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
            <a
              href="#pricing"
              className="clay-button clay-button-paper px-5 py-3.5 text-sm font-semibold"
            >
              See Credit Packs
            </a>
          </div>

          <div className="flex flex-wrap items-center gap-5 pt-2 text-xs font-medium text-[#5E5A53]">
            <span className="flex items-center gap-1.5">
              <Check className="h-3.5 w-3.5 text-[#168457]" /> No monthly lock-in
            </span>
            <span className="flex items-center gap-1.5">
              <Check className="h-3.5 w-3.5 text-[#168457]" /> Auto-refund on failed jobs
            </span>
            <span className="flex items-center gap-1.5">
              <Check className="h-3.5 w-3.5 text-[#168457]" /> Instant .zip Export Kits
            </span>
          </div>
        </div>

        {/* Realistic Export Kit Preview Card */}
        <div className="lg:col-span-5">
          <div className="clay-card p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-[#181715]/10 pb-3">
              <div>
                <p className="font-mono text-[11px] uppercase tracking-wider text-[#5E5A53]">
                  Export Kit Preview
                </p>
                <p className="font-display text-sm font-bold text-[#181715]">
                  podcast_ep42_clip01.zip
                </p>
              </div>
              <span className="rounded-full bg-[#168457]/12 px-2.5 py-1 font-mono text-xs font-bold tabular-nums text-[#168457]">
                YT 92 • IG 89
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-12 gap-3.5 items-stretch">
              <div className="sm:col-span-5 mx-auto w-full max-w-[200px] sm:max-w-none rounded-2xl bg-[#171614] p-2.5 flex flex-col justify-between aspect-[9/16] relative overflow-hidden border border-[#181715]/15">
                <div className="flex items-center justify-between text-[9px] font-mono text-[#FCFBF8]/70">
                  <span>SPLIT 9:16</span>
                  <span>0:48</span>
                </div>
                <div className="my-auto space-y-1.5 text-center">
                  <div className="mx-auto w-full rounded-md bg-[#FCFBF8]/95 px-2 py-1 text-[10px] font-bold text-[#181715]">
                    Why 90% fail early
                  </div>
                  <div className="h-14 rounded-lg bg-[#23211E] border border-white/10 flex items-center justify-center text-[10px] text-[#FCFBF8]/60 font-mono">
                    Speaker A
                  </div>
                  <div className="h-14 rounded-lg bg-[#23211E] border border-white/10 flex items-center justify-center text-[10px] text-[#FCFBF8]/60 font-mono">
                    Speaker B
                  </div>
                </div>
                <div className="text-center font-display text-[11px] font-extrabold tracking-tight text-[#FACC15]">
                  UNIT ECONOMICS MATTER
                </div>
              </div>

              <div className="sm:col-span-7 flex flex-col justify-between gap-2">
                <div className="clay-well p-3 space-y-2">
                  <p className="font-mono text-[10px] uppercase tracking-wider text-[#5E5A53]">
                    Included in .zip
                  </p>
                  <ul className="space-y-1.5 text-xs text-[#181715]">
                    <li className="flex items-center gap-2 font-mono text-[11px]">
                      <Film className="h-3.5 w-3.5 text-[#E54826]" />
                      clip_1080x1920.mp4
                    </li>
                    <li className="flex items-center gap-2 font-mono text-[11px]">
                      <ImageIcon className="h-3.5 w-3.5 text-[#168457]" />
                      thumb_text_9x16.jpg
                    </li>
                    <li className="flex items-center gap-2 font-mono text-[11px]">
                      <ImageIcon className="h-3.5 w-3.5 text-[#5E5A53]" />
                      thumb_clean_9x16.jpg
                    </li>
                    <li className="flex items-center gap-2 font-mono text-[11px]">
                      <FileArchive className="h-3.5 w-3.5 text-[#D97706]" />
                      post_copy.txt
                    </li>
                  </ul>
                </div>

                <div className="clay-well p-3 space-y-1">
                  <p className="font-mono text-[10px] text-[#5E5A53]">READY COPY</p>
                  <p className="text-xs font-medium text-[#181715] line-clamp-2">
                    Tag someone building right now. #startups #podcast #shorts
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 5 Specialized Agents + Interactive Before & After + 9 Looks Showcase */}
      <section className="space-y-8">
        <div className="clay-card p-6 sm:p-8 space-y-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-1">
              <p className="font-mono text-xs uppercase tracking-wider text-[#E54826] font-semibold">
                5 Specialized Editorial Agents + 9 Signature Looks
              </p>
              <h2 className="font-display text-2xl font-bold text-[#181715] sm:text-3xl">
                Every frame passes through your studio crew.
              </h2>
            </div>
            <Link
              href="/signup"
              className="clay-button clay-button-paper px-4 py-2 text-xs font-semibold"
            >
              Try All 9 Looks <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          <div className="grid gap-6 lg:grid-cols-12 items-center">
            <div className="lg:col-span-7 space-y-3">
              {AGENT_MASCOTS.map((ag) => (
                <div
                  key={ag.id}
                  className="group flex items-center gap-3.5 rounded-2xl border border-[#181715]/10 bg-[#FCFBF8] p-3.5 transition-all hover:-translate-y-0.5 hover:shadow-clay-sm"
                >
                  <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl border border-[#181715]/10 bg-[#F5F2EB] transition-transform group-hover:scale-105">
                    <img src={ag.src} alt={ag.name} className="h-12 w-12 object-contain" />
                  </div>
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="font-display text-sm font-bold text-[#181715]">{ag.name}</h3>
                      <span
                        className="rounded-full px-2 py-0.5 font-mono text-[9px] font-bold uppercase text-white"
                        style={{ backgroundColor: ag.accentHex }}
                      >
                        {ag.role}
                      </span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-[#5E5A53]">{ag.caption}</p>
                  </div>
                </div>
              ))}
            </div>

            <div className="lg:col-span-5">
              <BeforeAfterCompare
                beforeLabel="Before · Raw Clip"
                afterLabel="After · Aurora Look"
                accentHex="#F5C451"
              />
            </div>
          </div>

          {/* 9 Signature Looks Mascot Gallery */}
          <div className="border-t border-[#181715]/10 pt-5 space-y-3">
            <p className="font-mono text-[11px] font-bold uppercase tracking-wider text-[#5E5A53]">
              9 Art-Directed Looks (Plus Cloned Creator Styles)
            </p>
            <div className="grid grid-cols-3 sm:grid-cols-5 lg:grid-cols-9 gap-2.5">
              {[
                { id: "aurora", name: "Aurora", tag: "Gold & Serif" },
                { id: "layercut", name: "Layercut", tag: "Glass & 3D" },
                { id: "billboard", name: "Billboard", tag: "Neon 1.06x" },
                { id: "wine", name: "Wine", tag: "Velvet Studio" },
                { id: "eclipse", name: "Eclipse", tag: "Cobalt Slam" },
                { id: "spiral", name: "Spiral", tag: "Violet Orbs" },
                { id: "explainer", name: "Explainer", tag: "Paper Board" },
                { id: "retro", name: "Retro", tag: "16fps Poster" },
                { id: "vox_collage", name: "Vox Collage", tag: "Torn Maps" },
              ].map((lk) => (
                <div
                  key={lk.id}
                  className="flex flex-col items-center rounded-2xl border border-[#181715]/10 bg-[#FCFBF8] p-2.5 text-center transition-transform hover:-translate-y-0.5"
                >
                  <img
                    src={getLookMascotSrc(lk.id)}
                    alt={`${lk.name} look mascot`}
                    className="h-12 w-12 object-contain"
                  />
                  <span className="mt-1.5 font-display text-xs font-bold text-[#181715]">{lk.name}</span>
                  <span className="font-mono text-[9px] text-[#5E5A53]">{lk.tag}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* 3-Tile Asymmetric Bento Proof Grid */}
      <section className="space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-wider text-[#E54826] font-semibold">
              Built for real publishing workflows
            </p>
            <h2 className="mt-1 font-display text-2xl font-bold text-[#181715] sm:text-3xl">
              Zero awkward cuts. Zero blank templates.
            </h2>
          </div>
        </div>

        <div className="grid gap-5 md:grid-cols-12">
          <div className="clay-card p-6 md:col-span-5 space-y-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#E54826]/12 text-[#E54826]">
              <Scissors className="h-5 w-5" />
            </div>
            <h3 className="font-display text-lg font-bold text-[#181715]">
              Story- &amp; Joke-Complete Arcs
            </h3>
            <p className="text-sm leading-relaxed text-[#5E5A53]">
              Never chops mid-punchline to hit an arbitrary 45s timer. Setup, payoff,
              acoustic laugh tails, and shot boundaries snap cleanly up to a strict
              3:00 ceiling.
            </p>
          </div>

          <div className="clay-card p-6 md:col-span-4 space-y-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#168457]/12 text-[#168457]">
              <Languages className="h-5 w-5" />
            </div>
            <h3 className="font-display text-lg font-bold text-[#181715]">
              English, Hindi &amp; Hinglish
            </h3>
            <p className="text-sm leading-relaxed text-[#5E5A53]">
              Render pure Devanagari (<span className="font-devanagari">नोटों सैंस</span>)
              or 1-to-1 Romanized Hinglish karaoke subtitles with word-exact timing.
            </p>
          </div>

          <div className="clay-card p-6 md:col-span-3 space-y-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#D97706]/14 text-[#D97706]">
              <Sliders className="h-5 w-5" />
            </div>
            <h3 className="font-display text-lg font-bold text-[#181715]">
              Crop &amp; Copy Control
            </h3>
            <p className="text-sm leading-relaxed text-[#5E5A53]">
              Tweak shot layouts, drag split-screen panes, edit transcript words, and
              re-render in seconds.
            </p>
          </div>
        </div>
      </section>

      {/* Pricing Section with INR / USD Switcher */}
      <PricingSectionClient fallbackPacks={FALLBACK_PACKS} />

      {/* SEO & GEO Workflows + Comparisons Hub */}
      <section className="space-y-6">
        <div className="space-y-1.5">
          <p className="font-mono text-xs uppercase tracking-wider text-[#E54826] font-semibold">
            Workflows, Comparisons &amp; Specs
          </p>
          <h2 className="font-display text-2xl font-bold text-[#181715] sm:text-3xl">
            Built to rank your Shorts, Reels &amp; faceless channels
          </h2>
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {ALL_SEO_PAGES.map((item) => (
            <Link
              key={`${item.category}-${item.slug}`}
              href={`/${item.category}/${item.slug}`}
              className="clay-card p-5 flex flex-col justify-between gap-3 transition-transform hover:-translate-y-0.5"
            >
              <div className="space-y-2">
                <p className="font-mono text-[10px] uppercase tracking-wider text-[#E54826] font-semibold">
                  {item.badge}
                </p>
                <h3 className="font-display text-base font-bold text-[#181715]">
                  {item.title}
                </h3>
                <p className="text-xs leading-relaxed text-[#5E5A53] line-clamp-3">
                  {item.directAnswer}
                </p>
              </div>
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#181715]">
                Read guide <ArrowRight className="h-3.5 w-3.5 text-[#E54826]" />
              </span>
            </Link>
          ))}
        </div>
      </section>

      {/* Structured FAQ Section for Featured Snippets & AI Overviews */}
      <section className="clay-card p-6 sm:p-8 space-y-5">
        <div className="space-y-1">
          <p className="font-mono text-xs uppercase tracking-wider text-[#E54826] font-semibold">
            Frequently Asked Questions
          </p>
          <h2 className="font-display text-2xl font-bold text-[#181715]">
            Everything creators ask before clipping with Clipu
          </h2>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {HOME_FAQS.map((faq) => (
            <article
              key={faq.question}
              className="rounded-2xl border border-[#181715]/10 bg-[#FCFBF8] p-4 space-y-1.5"
            >
              <h3 className="font-display text-sm font-bold text-[#181715]">
                {faq.question}
              </h3>
              <p className="text-xs leading-relaxed text-[#5E5A53]">{faq.answer}</p>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
