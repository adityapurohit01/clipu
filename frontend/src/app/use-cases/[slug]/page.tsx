import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { SeoArticleTemplate } from "@/components/SeoArticleTemplate";
import { USE_CASE_PAGES, findSeoPage } from "@/lib/seoPages";

type Props = { params: Promise<{ slug: string }> };

export function generateStaticParams() {
  return USE_CASE_PAGES.map((p) => ({ slug: p.slug }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { slug } = await params;
  const page = findSeoPage("use-cases", slug);
  if (!page) return {};
  return {
    title: page.title,
    description: page.metaDescription,
    keywords: page.keywords,
    alternates: { canonical: `/use-cases/${slug}` },
    openGraph: {
      title: page.title,
      description: page.metaDescription,
      url: `/use-cases/${slug}`,
      type: "article",
    },
  };
}

export default async function UseCasePage({ params }: Props) {
  const { slug } = await params;
  const page = findSeoPage("use-cases", slug);
  if (!page) notFound();
  return <SeoArticleTemplate page={page} />;
}
