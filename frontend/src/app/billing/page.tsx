"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  Check,
  CheckCircle2,
  CreditCard,
  Loader2,
  RotateCcw,
  ShieldCheck,
  Zap,
} from "lucide-react";
import {
  completeMockCheckout,
  createBillingCheckout,
  getBillingLedger,
  getBillingPlans,
} from "@/lib/api";
import { useAuth } from "@/lib/supabase";
import { CreditPack, CreditTransaction } from "@/types/manifest";

function BillingContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { loading: authLoading, authenticated, billing, refreshBilling } = useAuth();

  const [currency, setCurrency] = useState<"INR" | "USD">("USD");
  const [packs, setPacks] = useState<CreditPack[]>([]);
  const [ledger, setLedger] = useState<CreditTransaction[]>([]);
  const [loadingPacks, setLoadingPacks] = useState(true);
  const [buyingPack, setBuyingPack] = useState<string | null>(null);
  const [reasonFilter, setReasonFilter] = useState<string>("ALL");
  const [toast, setToast] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!authLoading && !authenticated) {
      router.replace("/login");
    }
  }, [authLoading, authenticated, router]);

  const loadBillingData = useCallback(async () => {
    try {
      const [plansData, ledgerData] = await Promise.all([
        getBillingPlans(),
        authenticated ? getBillingLedger(50).catch(() => []) : Promise.resolve([]),
      ]);
      setPacks(plansData);
      if (ledgerData.length > 0) {
        setLedger(ledgerData);
      }
    } catch {
      // Non-fatal
    } finally {
      setLoadingPacks(false);
    }
  }, [authenticated]);

  useEffect(() => {
    void loadBillingData();
  }, [loadBillingData]);

  // Handle checkout return & mock completion
  useEffect(() => {
    const checkoutFlag = searchParams.get("checkout");
    const mockOrderId = searchParams.get("mock_order_id");

    if (mockOrderId && authenticated) {
      void (async () => {
        try {
          const res = await completeMockCheckout(mockOrderId);
          await refreshBilling();
          await loadBillingData();
          setToast(
            `Payment complete! Added +${res.credits_granted} credits (Balance: ${res.credit_balance}).`
          );
          router.replace("/billing");
        } catch (err) {
          setErrorMsg(
            err instanceof Error ? err.message : "Failed to complete mock checkout"
          );
        }
      })();
      return;
    }

    if (checkoutFlag === "success" && authenticated) {
      void refreshBilling().then(() => loadBillingData());
      setToast("Checkout completed — your credit balance has been refreshed.");
      router.replace("/billing");
    }
  }, [searchParams, authenticated, refreshBilling, loadBillingData, router]);

  async function handleBuy(packCode: string) {
    setErrorMsg(null);
    setToast(null);
    setBuyingPack(packCode);
    try {
      const returnUrl = `${window.location.origin}/billing?checkout=success`;
      const res = await createBillingCheckout(packCode, returnUrl);
      if (res.provider === "mock" || res.checkout_url.includes("mock_order_id=")) {
        const comp = await completeMockCheckout(res.order_id);
        await refreshBilling();
        await loadBillingData();
        setToast(
          `Purchased ${packCode}! Added +${comp.credits_granted} credits (Watermark unlocked).`
        );
      } else {
        window.location.href = res.checkout_url;
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not start checkout");
    } finally {
      setBuyingPack(null);
    }
  }

  if (authLoading) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center text-sm text-[#5E5A53]">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#E54826]" />
        Loading billing…
      </div>
    );
  }

  const user = billing?.user;
  const limits = billing?.limits;
  const transactions = ledger.length > 0 ? ledger : billing?.transactions || [];
  const filteredTx =
    reasonFilter === "ALL"
      ? transactions
      : transactions.filter((tx) => tx.reason === reasonFilter);

  return (
    <div className="mx-auto max-w-6xl space-y-8 sm:space-y-10 px-3 sm:px-6 pt-6 sm:pt-8 pb-24 md:pb-16">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link
            href="/dashboard"
            className="inline-flex min-h-[44px] items-center gap-1.5 text-xs font-semibold text-[#5E5A53] hover:text-[#181715]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Studio
          </Link>
          <h1 className="mt-2 font-display text-3xl font-bold text-[#181715]">
            Credits &amp; Billing
          </h1>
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

      {toast && (
        <div className="flex items-center gap-2 rounded-2xl border border-[#168457]/30 bg-[#168457]/10 px-4 py-3 text-xs font-medium text-[#168457]">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{toast}</span>
        </div>
      )}

      {errorMsg && (
        <div className="flex items-center gap-2 rounded-2xl border border-[#E54826]/30 bg-[#E54826]/10 px-4 py-3 text-xs font-medium text-[#E54826]">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Clay Balance Hero Card */}
      <div className="clay-card p-6 sm:p-8 flex flex-wrap items-center justify-between gap-6">
        <div className="space-y-2">
          <p className="font-mono text-xs uppercase tracking-wider text-[#5E5A53]">
            Available Balance
          </p>
          <div className="flex items-baseline gap-3">
            <span className="font-mono text-5xl font-bold tabular-nums text-[#181715]">
              {user?.credit_balance ?? 0}
            </span>
            <span className="font-display text-lg font-semibold text-[#5E5A53]">
              Credits
            </span>
          </div>
          <p className="text-xs text-[#5E5A53]">
            1 credit = 1 minute of source video. Failed jobs automatically refund.
          </p>
        </div>

        <div className="clay-well p-4 space-y-2.5 w-full sm:w-auto sm:min-w-[270px]">
          <div className="flex items-center justify-between gap-4 text-xs">
            <span className="text-[#5E5A53] shrink-0">Current Tier</span>
            <span className="rounded-full bg-[#181715] px-2.5 py-0.5 font-mono text-[11px] font-bold uppercase text-[#FCFBF8]">
              {user?.plan_tier || "free"}
            </span>
          </div>
          <div className="flex items-center justify-between gap-4 text-xs">
            <span className="text-[#5E5A53] shrink-0">Max Source Video</span>
            <span className="font-mono font-semibold text-[#181715] text-right">
              {limits?.max_minutes ?? 15} min
            </span>
          </div>
          <div className="flex items-center justify-between gap-4 text-xs">
            <span className="text-[#5E5A53] shrink-0">Export Quality</span>
            <span
              className={`font-mono font-semibold text-right ${
                limits?.watermark ? "text-[#D97706]" : "text-[#168457]"
              }`}
            >
              {limits?.watermark ? "Watermarked" : "Clean HD (No Watermark)"}
            </span>
          </div>
          <div className="flex items-center justify-between gap-4 text-xs">
            <span className="text-[#5E5A53] shrink-0">Kit Retention</span>
            <span className="font-mono font-semibold text-[#181715] text-right">
              {limits?.retention_days ?? 7} days
            </span>
          </div>
        </div>
      </div>

      {/* Credit Pack Grid */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-xl font-bold text-[#181715]">
            One-Time Credit Packs
          </h2>
          <span className="flex items-center gap-1.5 font-mono text-xs text-[#5E5A53]">
            <ShieldCheck className="h-3.5 w-3.5 text-[#168457]" />
            Provider: {billing?.payment_provider?.toUpperCase() || "DODO"}
          </span>
        </div>

        {loadingPacks ? (
          <div className="clay-card p-8 text-center text-sm text-[#5E5A53]">
            <Loader2 className="mx-auto mb-2 h-5 w-5 animate-spin text-[#E54826]" />
            Loading packs…
          </div>
        ) : (
          <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-4">
            {packs.map((pack) => {
              const isFeatured = pack.code === "creator_350";
              const priceLabel =
                currency === "INR"
                  ? pack.display_price_inr || pack.display_price
                  : pack.display_price;
              const isBusy = buyingPack === pack.code;
              return (
                <div
                  key={pack.code}
                  className={`clay-card flex flex-col justify-between p-6 ${
                    isFeatured ? "ring-2 ring-[#E54826]" : ""
                  }`}
                >
                  <div className="space-y-4">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="font-display text-lg font-bold text-[#181715]">
                        {pack.name}
                      </h3>
                      {pack.badge && (
                        <span className="rounded-full bg-[#E54826] px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase text-[#FCFBF8]">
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
                        {pack.credits} Credits
                      </p>
                    </div>

                    <ul className="space-y-2 text-xs text-[#5E5A53]">
                      {pack.features.map((f) => (
                        <li key={f} className="flex items-start gap-2">
                          <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#168457]" />
                          <span>{f}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <button
                    type="button"
                    disabled={buyingPack !== null}
                    onClick={() => void handleBuy(pack.code)}
                    className={`clay-button mt-6 w-full min-h-[44px] py-3 text-xs ${
                      isFeatured ? "clay-button-rec" : "clay-button-paper"
                    }`}
                  >
                    {isBusy ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <CreditCard className="h-4 w-4" />
                    )}
                    {isBusy ? "Starting Checkout…" : `Buy ${pack.credits} Credits`}
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Credit Ledger Table */}
      <section className="clay-card p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display text-lg font-bold text-[#181715]">
            Credit Ledger
          </h2>
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                { id: "ALL", label: "All" },
                { id: "pack_purchase", label: "Purchases" },
                { id: "signup_bonus", label: "Bonuses" },
                { id: "job_debit", label: "Debits" },
                { id: "job_refund", label: "Refunds" },
              ] as const
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setReasonFilter(f.id)}
                className={`min-h-[44px] sm:min-h-0 rounded-full px-3 py-1.5 sm:py-1 font-mono text-[11px] font-medium transition-colors ${
                  reasonFilter === f.id
                    ? "bg-[#181715] text-[#FCFBF8]"
                    : "bg-[#EAE5DC] text-[#5E5A53] hover:text-[#181715]"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {filteredTx.length === 0 ? (
          <p className="py-8 text-center text-xs text-[#5E5A53]">
            No transactions matching this filter.
          </p>
        ) : (
          <>
            {/* Mobile Stacked Ledger Cards (<768px — zero horizontal table overflow) */}
            <div className="space-y-2.5 md:hidden" data-testid="billing-ledger-mobile-cards">
              {filteredTx.map((tx) => {
                const positive = tx.delta >= 0;
                return (
                  <div
                    key={tx.id}
                    className="clay-well p-3.5 space-y-1.5 text-xs"
                  >
                    <div className="flex items-center justify-between gap-3">
                      <span className="inline-flex items-center gap-1.5 font-semibold text-[#181715] capitalize">
                        {tx.reason === "job_refund" && (
                          <RotateCcw className="h-3.5 w-3.5 text-[#168457]" />
                        )}
                        {tx.reason.replace(/_/g, " ")}
                      </span>
                      <span
                        className={`font-mono text-sm font-bold tabular-nums ${
                          positive ? "text-[#168457]" : "text-[#181715]"
                        }`}
                      >
                        {positive ? `+${tx.delta}` : tx.delta} cr
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#5E5A53]">
                      <span className="truncate max-w-[190px]">
                        {tx.job_id || tx.external_payment_id || "—"}
                      </span>
                      <span>{new Date(tx.created_at).toLocaleDateString()}</span>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Desktop Ledger Table (>=768px) */}
            <div className="hidden md:block overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#181715]/10 font-mono text-[10px] uppercase tracking-wider text-[#5E5A53]">
                    <th className="py-2.5 pr-4">Date</th>
                    <th className="py-2.5 pr-4">Reason</th>
                    <th className="py-2.5 pr-4">Reference</th>
                    <th className="py-2.5 text-right">Delta</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#181715]/8">
                  {filteredTx.map((tx) => {
                    const positive = tx.delta >= 0;
                    return (
                      <tr key={tx.id}>
                        <td className="py-3 pr-4 font-mono text-[11px] text-[#5E5A53] whitespace-nowrap">
                          {new Date(tx.created_at).toLocaleString()}
                        </td>
                        <td className="py-3 pr-4 font-medium text-[#181715]">
                          <span className="inline-flex items-center gap-1.5">
                            {tx.reason === "job_refund" && (
                              <RotateCcw className="h-3 w-3 text-[#168457]" />
                            )}
                            {tx.reason.replace(/_/g, " ")}
                          </span>
                        </td>
                        <td className="py-3 pr-4 font-mono text-[11px] text-[#5E5A53]">
                          {tx.job_id || tx.external_payment_id || "—"}
                        </td>
                        <td
                          className={`py-3 text-right font-mono font-bold tabular-nums ${
                            positive ? "text-[#168457]" : "text-[#181715]"
                          }`}
                        >
                          {positive ? `+${tx.delta}` : tx.delta}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>
    </div>
  );
}

export default function BillingPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-[60vh] items-center justify-center text-sm text-[#5E5A53]">
          <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#E54826]" />
          Loading billing…
        </div>
      }
    >
      <BillingContent />
    </Suspense>
  );
}
