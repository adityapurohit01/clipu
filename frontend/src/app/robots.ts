import type { MetadataRoute } from "next";
import { SITE_URL } from "@/lib/site";

export default function robots(): MetadataRoute.Robots {
  const disallowed = ["/dashboard", "/jobs/", "/billing", "/brand-kit", "/autopilot", "/api/"];

  return {
    rules: [
      { userAgent: "*", allow: "/", disallow: disallowed },
      { userAgent: "Googlebot", allow: "/", disallow: disallowed },
      { userAgent: "Bingbot", allow: "/", disallow: disallowed },
      { userAgent: "GPTBot", allow: "/", disallow: disallowed },
      { userAgent: "OAI-SearchBot", allow: "/", disallow: disallowed },
      { userAgent: "ChatGPT-User", allow: "/", disallow: disallowed },
      { userAgent: "PerplexityBot", allow: "/", disallow: disallowed },
      { userAgent: "ClaudeBot", allow: "/", disallow: disallowed },
      { userAgent: "anthropic-ai", allow: "/", disallow: disallowed },
      { userAgent: "Google-Extended", allow: "/", disallow: disallowed },
      { userAgent: "Applebot-Extended", allow: "/", disallow: disallowed },
    ],
    sitemap: `${SITE_URL}/sitemap.xml`,
    host: SITE_URL,
  };
}
