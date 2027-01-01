import { createClient } from "@aws-amplifygen3/backend-client-js";
import { BillingMeResponse, TierLimits, UserProfile } from "@/types/manifest";

const AMPLIFY_BACKEND_URL = (process.env.AMPLIFY_BACKEND_URL || "").trim();
const AMPLIFY_BACKEND_PUBLISHABLE_KEY = (
  process.env.AMPLIFY_BACKEND_PUBLISHABLE_KEY || ""
).trim();

export function isAmplifyConfigured(): boolean {
  return Boolean(AMPLIFY_BACKEND_URL && AMPLIFY_BACKEND_PUBLISHABLE_KEY);
}

let _backend: ReturnType<typeof createClient> | null = null;

export function getAmplifyBackend(): ReturnType<typeof createClient> | null {
  if (!isAmplifyConfigured()) return null;
  if (typeof window === "undefined") return null;
  if (!_backend) {
    _backend = createClient(AMPLIFY_BACKEND_URL, AMPLIFY_BACKEND_PUBLISHABLE_KEY, {
      auth: {
        authMode: "token",
        sessionStore: "localStorage",
        crossTabSync: true,
      },
    });
  }
  return _backend;
}

const TIER_LIMITS_MAP: Record<UserProfile["plan_tier"], TierLimits> = {
  free: { max_minutes: 30, max_active_jobs: 1, watermark: true, retention_days: 7 },
  starter: { max_minutes: 120, max_active_jobs: 2, watermark: false, retention_days: 30 },
  creator: { max_minutes: 300, max_active_jobs: 3, watermark: false, retention_days: 60 },
  pro: { max_minutes: 1200, max_active_jobs: 5, watermark: false, retention_days: 90 },
};

function normalizeTier(tier: unknown): UserProfile["plan_tier"] {
  const s = String(tier || "free").toLowerCase();
  if (s === "starter" || s === "creator" || s === "pro") return s;
  return "free";
}

export async function syncAmplifyProfile(user: {
  id: string;
  email?: string | null;
  name?: string | null;
}): Promise<BillingMeResponse | null> {
  const client = getAmplifyBackend();
  if (!client || !user?.id) return null;

  const fallbackTier: UserProfile["plan_tier"] = "free";
  const fallbackProfile: UserProfile = {
    id: user.id,
    email: (user.email || "").trim().toLowerCase(),
    full_name: (user.name || "").trim() || null,
    plan_tier: fallbackTier,
    credit_balance: 30,
  };

  try {
    const { data: existing, error: selectErr } = await client
      .from("profiles")
      .select("id, email, full_name, plan_tier, credit_balance")
      .eq("id", user.id)
      .maybeSingle();

    let row = existing as Record<string, unknown> | null;

    if (!row && !selectErr) {
      const { data: inserted } = await client
        .from("profiles")
        .insert({
          id: user.id,
          email: fallbackProfile.email,
          full_name: fallbackProfile.full_name || "",
        })
        .select("id, email, full_name, plan_tier, credit_balance")
        .maybeSingle();
      if (inserted) {
        row = inserted as Record<string, unknown>;
      } else {
        const { data: retried } = await client
          .from("profiles")
          .select("id, email, full_name, plan_tier, credit_balance")
          .eq("id", user.id)
          .maybeSingle();
        row = (retried as Record<string, unknown> | null) ?? null;
      }
    }

    const planTier = normalizeTier(row?.plan_tier);
    const creditBalance =
      typeof row?.credit_balance === "number"
        ? row.credit_balance
        : Number(row?.credit_balance ?? 30);

    return {
      user: {
        id: String(row?.id || fallbackProfile.id),
        email: String(row?.email || fallbackProfile.email),
        full_name: (row?.full_name as string | null) ?? fallbackProfile.full_name,
        plan_tier: planTier,
        credit_balance: Number.isFinite(creditBalance) ? creditBalance : 30,
      },
      limits: TIER_LIMITS_MAP[planTier],
      payment_provider: "amplify",
      transactions: [],
    };
  } catch {
    return {
      user: fallbackProfile,
      limits: TIER_LIMITS_MAP[fallbackTier],
      payment_provider: "amplify",
      transactions: [],
    };
  }
}
