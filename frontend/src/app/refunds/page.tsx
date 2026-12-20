import Link from "next/link";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

export default function RefundsPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6 pb-24">
      <div className="clay-card p-6 sm:p-8 space-y-6">
        <div className="space-y-2 border-b border-[#181715]/10 pb-4">
          <p className="font-mono text-xs font-semibold uppercase tracking-wider text-[#E54826]">
            Billing &amp; Compliance
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-[#181715]">
            Refunds, Cancellations &amp; Credit Protection
          </h1>
          <p className="font-mono text-xs text-[#5E5A53]">
            Last updated: December 20, 2026
          </p>
        </div>

        <div className="space-y-4 text-sm leading-relaxed text-[#5E5A53]">
          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              1. Automatic In-App Credit Refunds
            </h2>
            <p>
              Every {APP_NAME} job is protected by atomic credit reservation. If a job fails
              during ingestion, transcription, or rendering—or produces 0 usable clips—100% of
              reserved credits are automatically refunded back to your ledger balance immediately.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              2. Payment Pack Refunds (7-Day Window)
            </h2>
            <p>
              Because {APP_NAME} sells one-time credit packs rather than auto-renewing monthly
              subscriptions, there is nothing to cancel to prevent future charges. If you purchased
              a credit pack by mistake and have not consumed any credits from that pack, you may
              request a full refund to your original payment method within 7 calendar days of
              purchase.
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              3. Processing Time
            </h2>
            <p>
              Approved payment refunds are initiated within 2 business days and typically settle to
              your original card, UPI, or bank account within 5–7 business days depending on your
              issuing bank or payment gateway (Razorpay / Dodo Payments).
            </p>
          </section>

          <section className="space-y-1.5">
            <h2 className="font-display text-base font-bold text-[#181715]">
              4. How to Request a Refund
            </h2>
            <p>
              Email us with your account email and order/payment reference via our{" "}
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
