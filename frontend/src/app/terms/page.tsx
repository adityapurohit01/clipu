import Link from "next/link";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

export default function TermsPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6 pb-24">
      <div className="clay-card p-6 sm:p-8 space-y-6">
        <div className="space-y-2 border-b border-[#181715]/10 pb-4">
          <p className="font-mono text-xs font-semibold uppercase tracking-wider text-[#E54826]">
            Legal
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#181715]">
            Terms of Service
          </h1>
          <p className="font-mono text-xs text-[#5E5A53]">
            Last updated: December 20, 2026
          </p>
        </div>

        <div className="space-y-4 text-sm leading-relaxed text-[#5E5A53]">
          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              1. Service Overview
            </h2>
            <p>
              {APP_NAME} provides automated and interactive video clipping, transcription,
              captioning, framing, and thumbnail export tools (&ldquo;Service&rdquo;). By creating an
              account or purchasing credit packs, you agree to these Terms.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              2. Pay-As-You-Go Credits &amp; Pricing
            </h2>
            <p>
              {APP_NAME} operates on one-time credit packs (1 credit = 1 minute of source video
              processed, rounded up, with optional feature multipliers shown before job launch).
              Credits have no recurring subscription lock-in. Free signup credits render with a
              small {APP_NAME} watermark; paid credit packs unlock clean 1080p HD exports and
              extended retention windows.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              3. Content Ownership &amp; Acceptable Use
            </h2>
            <p>
              You retain 100% ownership of your uploaded source videos, custom fonts, brand kits,
              and exported clips. You represent that you hold the necessary rights or licenses to
              process any uploaded video or public URL submitted through {APP_NAME}. Automated
              abuse, unauthorized scraping, or illegal content is strictly prohibited.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              4. Asset Retention &amp; Availability
            </h2>
            <p>
              Raw source video files are purged after processing. Rendered clips and export kits
              remain downloadable during your tier&apos;s retention window (7 days for Free, 30+ days
              for paid tiers) before automatic cleanup.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              5. Support &amp; Governing Inquiries
            </h2>
            <p>
              For billing, copyright, or account questions, visit our{" "}
              <Link href="/contact" className="font-semibold text-[#E54826] hover:underline">
                Contact page
              </Link>{" "}
              or review our{" "}
              <Link href="/refunds" className="font-semibold text-[#E54826] hover:underline">
                Refunds &amp; Credits Policy
              </Link>
              .
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
