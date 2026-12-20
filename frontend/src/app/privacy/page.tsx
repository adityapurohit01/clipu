import Link from "next/link";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

export default function PrivacyPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6 pb-24">
      <div className="clay-card p-6 sm:p-8 space-y-6">
        <div className="space-y-2 border-b border-[#181715]/10 pb-4">
          <p className="font-mono text-xs font-semibold uppercase tracking-wider text-[#E54826]">
            Legal
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#181715]">
            Privacy Policy
          </h1>
          <p className="font-mono text-xs text-[#5E5A53]">
            Last updated: December 20, 2026
          </p>
        </div>

        <div className="space-y-4 text-sm leading-relaxed text-[#5E5A53]">
          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              1. Information We Collect
            </h2>
            <p>
              We collect only the account information needed to authenticate you and track credit
              balances (email address, display name, and billing transaction records). Payment card
              and UPI details are handled directly by our payment partners (Razorpay / Dodo
              Payments) and are never stored on {APP_NAME} servers.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              2. Media Processing &amp; AI Subprocessors
            </h2>
            <p>
              Audio tracks, transcripts, and selected video keyframes are processed solely to
              transcribe speech, identify story arcs, and render your clips and thumbnails. Raw
              source files are deleted after processing, and rendered exports expire automatically
              according to your plan&apos;s retention policy.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              3. Tenant Isolation &amp; Security
            </h2>
            <p>
              All jobs, clips, custom fonts, Brand Kits, and media downloads are strictly scoped to
              your authenticated account using signed URLs and tenant access checks.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              4. Data Deletion Requests
            </h2>
            <p>
              You may delete Brand Kits and custom fonts directly from the{" "}
              <Link href="/brand-kit" className="font-semibold text-[#E54826] hover:underline">
                Brand Kit Studio
              </Link>{" "}
              or request full account deletion via our{" "}
              <Link href="/contact" className="font-semibold text-[#E54826] hover:underline">
                Contact page
              </Link>
              .
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
