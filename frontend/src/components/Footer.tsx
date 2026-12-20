import Link from "next/link";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

export function Footer() {
  return (
    <footer className="border-t border-[#181715]/10 bg-[#F5F2EB] px-4 py-8 sm:px-6">
      <div className="mx-auto flex max-w-6xl flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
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
    </footer>
  );
}

export default Footer;
