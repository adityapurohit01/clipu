"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Check, ShieldCheck, Zap } from "lucide-react";
import { getBillingPlans } from "@/lib/api";
import { useAuth } from "@/lib/supabase";
import { CreditPack } from "@/types/manifest";

export function AuthenticatedHomeRedirect() {
  const router = useRouter();
  const { loading, authenticated } = useAuth();

  useEffect(() => {
    if (!loading && authenticated) {
      router.replace("/dashboard");
    }
  }, [loading, authenticated, router]);

  return null;
}

export function PricingSectionClient({
  fallbackPacks,
}: {
  fallbackPacks: CreditPack[];
}) {
  const { authenticated } = useAuth();
  const [currency, setCurrency] = useState<"INR" | "USD">("USD");
  const [packs, setPacks] = useState<CreditPack[]>(fallbackPacks);

  useEffect(() => {
    getBillingPlans()
      .then((data) => {
        if (Array.isArray(data) && data.length > 0) {
          setPacks(data);
        }
      })
      .catch(() => {});
  }, []);

  return (
    <section id="pricing" className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="font-mono text-xs uppercase tracking-wider text-[#E54826] font-semibold">
            Transparent Pay-As-You-Go
          </p>
          <h2 className="font-display text-2xl font-bold text-[#181715] sm:text-3xl">
            Buy credit packs once. Never pay idle subscriptions.
          </h2>
        </div>

        <div className="clay-well inline-flex p-1">
          <button
            type="button"
            onClick={() => setCurrency("INR")}
            className={`min-h-[44px] sm:min-h-0 rounded-xl px-3.5 py-1.5 font-mono text-xs font-semibold transition-colors ${
              currency === "INR"
                ? "bg-[#FCFBF8] text-[#181715] shadow-clay-sm"
                : "text-[#5E5A53]"
            }`}
          >
            INR (₹)
          </button>
          <button
            type="button"
            onClick={() => setCurrency("USD")}
            className={`min-h-[44px] sm:min-h-0 rounded-xl px-3.5 py-1.5 font-mono text-xs font-semibold transition-colors ${
              currency === "USD"
                ? "bg-[#FCFBF8] text-[#181715] shadow-clay-sm"
                : "text-[#5E5A53]"
            }`}
          >
            USD ($)
          </button>
        </div>
      </div>

      <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-4">
        <div className="clay-card flex flex-col justify-between p-6">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <span className="font-display text-lg font-bold text-[#181715]">Free Trial</span>
              <span className="rounded-full bg-[#EAE5DC] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#5E5A53]">
                FREE
              </span>
            </div>
            <div>
              <p className="font-mono text-3xl font-bold tabular-nums text-[#181715]">
                {currency === "INR" ? "₹0" : "$0"}
              </p>
              <p className="mt-1 font-mono text-xs text-[#168457] font-semibold">
                30 signup credits included
              </p>
            </div>
            <ul className="space-y-2 text-xs text-[#5E5A53]">
              <li className="flex items-start gap-2">
                <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#168457]" />
                <span>Up to 15-min source videos</span>
              </li>
              <li className="flex items-start gap-2">
                <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#168457]" />
                <span>Subtle top-right Clipu badge</span>
              </li>
              <li className="flex items-start gap-2">
                <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#168457]" />
                <span>Full .zip Export Kit included</span>
              </li>
            </ul>
          </div>

          <Link
            href={authenticated ? "/dashboard" : "/signup"}
            className="clay-button clay-button-paper mt-6 min-h-[44px] w-full py-2.5 text-xs"
          >
            Start Free
          </Link>
        </div>

        {packs.map((pack) => {
          const isFeatured = Boolean(pack.badge);
          const priceLabel =
            currency === "INR"
              ? pack.display_price_inr || pack.display_price
              : pack.display_price;
          return (
            <div
              key={pack.code}
              className={`clay-card flex flex-col justify-between p-6 ${
                isFeatured ? "ring-2 ring-[#E54826]" : ""
              }`}
            >
              <div className="space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-display text-lg font-bold text-[#181715]">
                    {pack.name}
                  </span>
                  {pack.badge && (
                    <span className="rounded-full bg-[#E54826] px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wide text-[#FCFBF8]">
                      {pack.badge}
                    </span>
                  )}
                </div>

                <div>
                  <p className="font-mono text-3xl font-bold tabular-nums text-[#181715]">
                    {priceLabel}
                  </p>
                  <p className="mt-1 flex items-center gap-1 font-mono text-xs font-semibold text-[#168457]">
                    <Zap className="h-3.5 w-3.5 fill-[#168457]" />
                    {pack.credits} Credits (one-time)
                  </p>
                </div>

                <ul className="space-y-2 text-xs text-[#5E5A53]">
                  {pack.features.map((feat) => (
                    <li key={feat} className="flex items-start gap-2">
                      <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#168457]" />
                      <span>{feat}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <Link
                href={authenticated ? `/billing?pack=${pack.code}` : "/signup"}
                className={`clay-button mt-6 min-h-[44px] w-full py-2.5 text-xs ${
                  isFeatured ? "clay-button-rec" : "clay-button-paper"
                }`}
              >
                Get {pack.credits} Credits
              </Link>
            </div>
          );
        })}
      </div>

      <div className="clay-well flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 text-xs text-[#5E5A53]">
        <span className="flex items-center gap-2 font-medium text-[#181715]">
          <ShieldCheck className="h-4 w-4 text-[#168457]" />
          Atomic Credit Protection: Failed or zero-clip jobs refund automatically.
        </span>
        <span className="font-mono">1 credit = 1 minute of source video (rounded up)</span>
      </div>
    </section>
  );
}
