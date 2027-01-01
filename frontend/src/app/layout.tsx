import type { Metadata, Viewport } from "next";
import "./globals.css";
import { AuthProvider } from "@/lib/supabase";
import Navbar from "@/components/Navbar";
import Footer from "@/components/Footer";

const GOOGLE_FONTS_HREF =
  "https://fonts.googleapis.com/css2?" +
  [
    "family=Bricolage+Grotesque:wght@500;600;700;800",
    "family=DM+Sans:wght@400;500;600;700",
    "family=Noto+Sans+Devanagari:wght@500;700",
    "family=JetBrains+Mono:wght@400;500;600;700",
    "family=Montserrat:wght@400;700;800;900",
    "family=Inter:wght@700",
    "family=Anton",
    "family=Bebas+Neue",
    "family=Luckiest+Guy",
    "family=Playfair+Display:wght@700",
    "family=DM+Serif+Display",
    "family=Rock+Salt",
    "family=Poppins:wght@700;800",
  ].join("&") +
  "&display=swap";

const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "Clipu";

export const metadata: Metadata = {
  title: `${APP_NAME} — Long Videos to Shorts & Reels Studio`,
  description:
    "Turn long YouTube videos and podcasts into ready-to-post 9:16 Shorts and Reels with karaoke captions, 9:16 thumbnails, and copy kits.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        {/* eslint-disable-next-line @next/next/no-page-custom-font */}
        <link rel="stylesheet" href={GOOGLE_FONTS_HREF} />
      </head>
      <body className="min-h-[100dvh] overflow-x-clip bg-[#F5F2EB] text-[#181715] font-sans antialiased selection:bg-[#E54826]/15 selection:text-[#181715] flex flex-col">
        <AuthProvider>
          <Navbar />
          <main className="flex-1 pb-[env(safe-area-inset-bottom)]">{children}</main>
          <Footer />
        </AuthProvider>
      </body>
    </html>
  );
}
