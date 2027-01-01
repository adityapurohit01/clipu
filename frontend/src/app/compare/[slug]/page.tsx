import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { SeoArticleTemplate } from "@/components/SeoArticleTemplate";
import { COMPARISON_PAGES, findSeoPage } from "@/lib/seoPages";

type Props = { params: Promise<{ slug: string }> };

export function generateStaticParams() {
  return COMPARISON_PAGES.map((p) => ({ slug: p.slug }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { slug } = await params;
  const page = findSeoPage("compare", slug);
  if (!page) return {};
  return {
    title: page.title,
    description: page.metaDescription,
    keywords: page.keywords,
    alternates: { canonical: `/compare/${slug}` },
    openGraph: {
      title: page.title,
      description: page.metaDescription,
      url: `/compare/${slug}`,
      type: "article",
    },
  };
}

export default async function ComparePage({ params }: Props) {
  const { slug } = await params;
  const page = findSeoPage("compare", slug);
  if (!page) notFound();
  return <SeoArticleTemplate page={page} />;
}
