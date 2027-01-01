import Link from "next/link";
import { ArrowRight, Check } from "lucide-react";
import { StructuredData } from "@/components/StructuredData";
import { ALL_SEO_PAGES, SeoPageSpec } from "@/lib/seoPages";
import { SITE_NAME, SITE_URL } from "@/lib/site";

export function SeoArticleTemplate({ page }: { page: SeoPageSpec }) {
  const canonicalPath = `/${page.category}/${page.slug}`;
  const fullUrl = `${SITE_URL}${canonicalPath}`;

  const jsonLd = {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "BreadcrumbList",
        itemListElement: [
          { "@type": "ListItem", position: 1, name: SITE_NAME, item: SITE_URL },
          { "@type": "ListItem", position: 2, name: page.title, item: fullUrl },
        ],
      },
      {
        "@type": "Article",
        headline: page.h1,
        description: page.metaDescription,
        mainEntityOfPage: fullUrl,
        author: { "@type": "Organization", name: SITE_NAME, url: SITE_URL },
        publisher: { "@type": "Organization", name: SITE_NAME, url: SITE_URL },
      },
      {
        "@type": "FAQPage",
        mainEntity: page.faqs.map((faq) => ({
          "@type": "Question",
          name: faq.question,
          acceptedAnswer: { "@type": "Answer", text: faq.answer },
        })),
      },
    ],
  };

  const related = ALL_SEO_PAGES.filter(
    (other) => !(other.category === page.category && other.slug === page.slug)
  ).slice(0, 3);

  return (
    <article className="mx-auto max-w-5xl space-y-10 px-4 py-8 sm:px-6 sm:py-12">
      <StructuredData data={jsonLd} />

      <nav aria-label="Breadcrumb" className="text-xs font-mono text-[#5E5A53]">
        <Link href="/" className="hover:text-[#181715]">
          {SITE_NAME}
        </Link>{" "}
        / <span className="text-[#181715]">{page.title}</span>
      </nav>

      <header className="clay-card p-6 sm:p-8 space-y-5">
        <p className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#E54826]">
          {page.badge}
        </p>
        <h1 className="font-display text-3xl font-extrabold leading-tight text-[#181715] sm:text-5xl">
          {page.h1}
        </h1>
        <p className="rounded-2xl border border-[#168457]/20 bg-[#168457]/8 p-4 text-sm leading-relaxed text-[#181715] sm:text-base">
          {page.directAnswer}
        </p>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {page.stats.map((st) => (
            <div key={st.label} className="clay-well p-3">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[#5E5A53]">
                {st.label}
              </p>
              <p className="mt-1 font-display text-sm font-bold text-[#181715]">
                {st.value}
              </p>
            </div>
          ))}
        </div>

        <div className="pt-1 flex flex-wrap gap-3">
          <Link
            href={page.ctaHref}
            className="clay-button clay-button-rec px-6 py-3 text-sm font-semibold"
          >
            {page.ctaLabel}
            <ArrowRight className="h-4 w-4" />
          </Link>
          <Link
            href="/#pricing"
            className="clay-button clay-button-paper px-5 py-3 text-sm font-semibold"
          >
            View Credit Packs
          </Link>
        </div>
      </header>

      {page.comparisonTable && (
        <section className="clay-card p-6 sm:p-8 space-y-4 overflow-x-auto">
          <h2 className="font-display text-2xl font-bold text-[#181715]">
            Side-by-Side Breakdown
          </h2>
          <table className="w-full min-w-[540px] border-collapse text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-[#181715]/15 font-mono text-[11px] uppercase tracking-wider text-[#5E5A53]">
                {page.comparisonTable.headers.map((h) => (
                  <th key={h} className="py-2.5 pr-4 font-semibold">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {page.comparisonTable.rows.map((row) => (
                <tr key={row[0]} className="border-b border-[#181715]/10">
                  {row.map((cell, idx) => (
                    <td
                      key={`${row[0]}-${idx}`}
                      className={`py-3 pr-4 align-top ${
                        idx === 0
                          ? "font-semibold text-[#181715]"
                          : idx === 1
                            ? "text-[#168457] font-medium"
                            : "text-[#5E5A53]"
                      }`}
                    >
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <div className="space-y-5">
        {page.sections.map((sec) => (
          <section key={sec.heading} className="clay-card p-6 sm:p-8 space-y-3">
            <h2 className="font-display text-xl font-bold text-[#181715] sm:text-2xl">
              {sec.heading}
            </h2>
            <p className="text-sm leading-relaxed text-[#5E5A53] sm:text-base">
              {sec.body}
            </p>
            {sec.bullets && (
              <ul className="space-y-2 pt-1 text-sm text-[#181715]">
                {sec.bullets.map((b) => (
                  <li key={b} className="flex items-start gap-2">
                    <Check className="mt-1 h-4 w-4 shrink-0 text-[#168457]" />
                    <span>{b}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        ))}
      </div>

      <section className="clay-card p-6 sm:p-8 space-y-4">
        <h2 className="font-display text-xl font-bold text-[#181715]">
          Frequently Asked Questions
        </h2>
        <div className="space-y-3">
          {page.faqs.map((faq) => (
            <div
              key={faq.question}
              className="rounded-2xl border border-[#181715]/10 bg-[#FCFBF8] p-4 space-y-1"
            >
              <h3 className="font-display text-sm font-bold text-[#181715]">
                {faq.question}
              </h3>
              <p className="text-xs leading-relaxed text-[#5E5A53] sm:text-sm">
                {faq.answer}
              </p>
            </div>
          ))}
        </div>
      </section>

      <section className="space-y-4">
        <h2 className="font-display text-lg font-bold text-[#181715]">
          More Clipu Guides &amp; Comparisons
        </h2>
        <div className="grid gap-4 sm:grid-cols-3">
          {related.map((rel) => (
            <Link
              key={`${rel.category}-${rel.slug}`}
              href={`/${rel.category}/${rel.slug}`}
              className="clay-card p-4 space-y-1.5 hover:-translate-y-0.5 transition-transform"
            >
              <p className="font-mono text-[10px] uppercase tracking-wider text-[#E54826]">
                {rel.badge}
              </p>
              <p className="font-display text-sm font-bold text-[#181715]">
                {rel.title}
              </p>
            </Link>
          ))}
        </div>
      </section>
    </article>
  );
}
