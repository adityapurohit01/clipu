import Link from "next/link";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

export function Footer() {
  return (
    <footer className="border-t border-[#181715]/10 bg-[#F5F2EB] px-4 py-10 sm:px-6">
      <div className="mx-auto max-w-6xl space-y-6">
        <div className="grid gap-4 border-b border-[#181715]/10 pb-6 sm:grid-cols-3 text-xs">
          <div className="space-y-1.5">
            <p className="font-mono text-[10px] font-bold uppercase tracking-wider text-[#5E5A53]">
              Workflows
            </p>
            <div className="flex flex-col gap-1.5 text-[#5E5A53]">
              <Link href="/use-cases/hindi-hinglish-reels-generator" className="hover:text-[#181715]">
                Hindi &amp; Hinglish Reels Maker
              </Link>
              <Link href="/use-cases/podcast-to-youtube-shorts" className="hover:text-[#181715]">
                Podcast to YouTube Shorts
              </Link>
              <Link href="/use-cases/faceless-ai-video-generator" className="hover:text-[#181715]">
                Faceless Script-to-Reel AI
              </Link>
            </div>
          </div>

          <div className="space-y-1.5">
            <p className="font-mono text-[10px] font-bold uppercase tracking-wider text-[#5E5A53]">
              Comparisons &amp; Guides
            </p>
            <div className="flex flex-col gap-1.5 text-[#5E5A53]">
              <Link href="/compare/clipu-vs-opusclip" className="hover:text-[#181715]">
                Clipu vs OpusClip
              </Link>
              <Link href="/compare/clipu-vs-submagic" className="hover:text-[#181715]">
                Clipu vs Submagic
              </Link>
              <Link
                href="/guides/youtube-shorts-instagram-reels-safe-zones-2026"
                className="hover:text-[#181715]"
              >
                2026 Shorts &amp; Reels Safe Zones
              </Link>
            </div>
          </div>

          <div className="space-y-1.5">
            <p className="font-mono text-[10px] font-bold uppercase tracking-wider text-[#5E5A53]">
              AI &amp; Search Specs
            </p>
            <div className="flex flex-col gap-1.5 text-[#5E5A53]">
              <a href="/llms.txt" className="hover:text-[#181715]">
                llms.txt Summary
              </a>
              <a href="/llms-full.txt" className="hover:text-[#181715]">
                llms-full.txt Reference
              </a>
              <a href="/sitemap.xml" className="hover:text-[#181715]">
                XML Sitemap
              </a>
            </div>
          </div>
        </div>

        <div className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
          <div className="space-y-1">
            <p className="font-display text-sm font-bold text-[#181715]">
              {APP_NAME} Studio
            </p>
            <p className="text-xs text-[#5E5A53]">
              Long-form video to story-complete 9:16 Shorts &amp; Reels. © {new Date().getFullYear()} {APP_NAME}.
            </p>
          </div>

          <nav
            aria-label="Legal and support"
            className="flex flex-wrap items-center gap-2 sm:gap-4 text-xs font-medium text-[#5E5A53]"
          >
            <Link
              href="/terms"
              className="inline-flex min-h-[44px] items-center px-2 hover:text-[#181715]"
            >
              Terms of Service
            </Link>
            <Link
              href="/privacy"
              className="inline-flex min-h-[44px] items-center px-2 hover:text-[#181715]"
            >
              Privacy Policy
            </Link>
            <Link
              href="/refunds"
              className="inline-flex min-h-[44px] items-center px-2 hover:text-[#181715]"
            >
              Refunds &amp; Credits
            </Link>
            <Link
              href="/contact"
              className="inline-flex min-h-[44px] items-center px-2 hover:text-[#181715]"
            >
              Contact
            </Link>
          </nav>
        </div>
      </div>
    </footer>
  );
}

export default Footer;
