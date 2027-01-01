import { NextResponse } from "next/server";
import { ALL_SEO_PAGES } from "@/lib/seoPages";
import { INDEXNOW_KEY, SITE_URL } from "@/lib/site";

export async function POST(request: Request) {
  const adminSecret = process.env.INDEXNOW_ADMIN_SECRET;
  if (adminSecret) {
    const authHeader = request.headers.get("authorization") || "";
    if (authHeader !== `Bearer ${adminSecret}`) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
  }

  let bodyUrls: string[] | null = null;
  try {
    const parsed = await request.json();
    if (Array.isArray(parsed?.urls)) {
      bodyUrls = parsed.urls.filter((u: unknown): u is string => typeof u === "string");
    }
  } catch {
    // Allow empty body to submit all sitemap URLs
  }

  const defaultUrls = [
    `${SITE_URL}/`,
    `${SITE_URL}/signup`,
    ...ALL_SEO_PAGES.map((p) => `${SITE_URL}/${p.category}/${p.slug}`),
  ];
  const urlList = bodyUrls && bodyUrls.length > 0 ? bodyUrls : defaultUrls;
  const host = new URL(SITE_URL).host;

  try {
    const res = await fetch("https://api.indexnow.org/indexnow", {
      method: "POST",
      headers: { "Content-Type": "application/json; charset=utf-8" },
      body: JSON.stringify({
        host,
        key: INDEXNOW_KEY,
        keyLocation: `${SITE_URL}/${INDEXNOW_KEY}.txt`,
        urlList,
      }),
    });

    return NextResponse.json(
      { ok: res.ok, status: res.status, submitted: urlList.length, urls: urlList },
      { status: res.ok ? 200 : 502 }
    );
  } catch (err) {
    return NextResponse.json(
      { ok: false, error: err instanceof Error ? err.message : "IndexNow request failed" },
      { status: 500 }
    );
  }
}
