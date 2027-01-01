import type { MetadataRoute } from "next";
import { ALL_SEO_PAGES } from "@/lib/seoPages";
import { SITE_URL } from "@/lib/site";

export default function sitemap(): MetadataRoute.Sitemap {
  const now = new Date();

  const staticRoutes: MetadataRoute.Sitemap = [
    { url: `${SITE_URL}/`, lastModified: now, changeFrequency: "daily", priority: 1.0 },
    { url: `${SITE_URL}/signup`, lastModified: now, changeFrequency: "weekly", priority: 0.8 },
    { url: `${SITE_URL}/login`, lastModified: now, changeFrequency: "monthly", priority: 0.5 },
    { url: `${SITE_URL}/contact`, lastModified: now, changeFrequency: "monthly", priority: 0.4 },
    { url: `${SITE_URL}/privacy`, lastModified: now, changeFrequency: "yearly", priority: 0.3 },
    { url: `${SITE_URL}/terms`, lastModified: now, changeFrequency: "yearly", priority: 0.3 },
    { url: `${SITE_URL}/refunds`, lastModified: now, changeFrequency: "yearly", priority: 0.3 },
  ];

  const programmaticRoutes: MetadataRoute.Sitemap = ALL_SEO_PAGES.map((page) => ({
    url: `${SITE_URL}/${page.category}/${page.slug}`,
    lastModified: now,
    changeFrequency: "weekly",
    priority: page.category === "use-cases" ? 0.9 : 0.85,
  }));

  return [...staticRoutes, ...programmaticRoutes];
}
