import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { SeoArticleTemplate } from "@/components/SeoArticleTemplate";
import { GUIDE_PAGES, findSeoPage } from "@/lib/seoPages";

type Props = { params: Promise<{ slug: string }> };

export function generateStaticParams() {
  return GUIDE_PAGES.map((p) => ({ slug: p.slug }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { slug } = await params;
  const page = findSeoPage("guides", slug);
  if (!page) return {};
  return {
    title: page.title,
    description: page.metaDescription,
    keywords: page.keywords,
    alternates: { canonical: `/guides/${slug}` },
    openGraph: {
      title: page.title,
      description: page.metaDescription,
      url: `/guides/${slug}`,
      type: "article",
    },
  };
}

export default async function GuidePage({ params }: Props) {
  const { slug } = await params;
  const page = findSeoPage("guides", slug);
  if (!page) notFound();
  return <SeoArticleTemplate page={page} />;
}
