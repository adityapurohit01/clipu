import Link from "next/link";
import { Mail, MessageSquare, ShieldCheck } from "lucide-react";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

export default function ContactPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6 pb-24">
      <div className="clay-card p-6 sm:p-8 space-y-6">
        <div className="space-y-2 border-b border-[#181715]/10 pb-4">
          <p className="font-mono text-xs font-semibold uppercase tracking-wider text-[#E54826]">
            Support &amp; Billing Desk
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#181715]">
            Contact {APP_NAME}
          </h1>
          <p className="text-sm text-[#5E5A53]">
            Questions about credit packs, Razorpay/Dodo receipts, custom fonts, or failed jobs?
            Reach our support desk directly.
          </p>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <div className="clay-well p-5 space-y-2.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#E54826]/12 text-[#E54826]">
              <Mail className="h-5 w-5" />
            </div>
            <h2 className="font-display text-base font-bold text-[#181715]">
              Email Support &amp; Refunds
            </h2>
            <p className="text-xs leading-relaxed text-[#5E5A53]">
              Include your registered email address and Job ID or Payment Order ID for fastest
              resolution (response within 1 business day).
            </p>
            <a
              href="mailto:support@clipu.app"
              className="inline-flex min-h-[44px] items-center font-mono text-xs font-bold text-[#E54826] hover:underline"
            >
              support@clipu.app
            </a>
          </div>

          <div className="clay-well p-5 space-y-2.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#168457]/12 text-[#168457]">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <h2 className="font-display text-base font-bold text-[#181715]">
              Billing &amp; Compliance Info
            </h2>
            <p className="text-xs leading-relaxed text-[#5E5A53]">
              Business Name: {APP_NAME} Studio Technologies
              <br />
              Support Hours: Mon–Fri, 10:00 AM – 7:00 PM IST
              <br />
              Governing Policies:{" "}
              <Link href="/terms" className="underline hover:text-[#181715]">
                Terms
              </Link>{" "}
              ·{" "}
              <Link href="/privacy" className="underline hover:text-[#181715]">
                Privacy
              </Link>{" "}
              ·{" "}
              <Link href="/refunds" className="underline hover:text-[#181715]">
                Refunds
              </Link>
            </p>
          </div>
        </div>

        <div className="clay-well flex flex-wrap items-center justify-between gap-3 p-4 text-xs text-[#5E5A53]">
          <span className="flex items-center gap-2">
            <MessageSquare className="h-4 w-4 text-[#E54826]" />
            Need to check your credit ledger or top up?
          </span>
          <Link
            href="/billing"
            className="clay-button clay-button-paper min-h-[44px] px-4 py-2 text-xs"
          >
            Open Billing &amp; Ledger
          </Link>
        </div>
      </div>
    </div>
  );
}
