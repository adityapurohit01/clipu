import type { Metadata, Viewport } from "next";
import {
  Anton,
  Bebas_Neue,
  Bricolage_Grotesque,
  DM_Sans,
  DM_Serif_Display,
  Inter,
  JetBrains_Mono,
  Luckiest_Guy,
  Montserrat,
  Noto_Sans_Devanagari,
  Playfair_Display,
  Poppins,
  Rock_Salt,
} from "next/font/google";
import "./globals.css";
import { AuthProvider } from "@/lib/supabase";
import Navbar from "@/components/Navbar";
import Footer from "@/components/Footer";

const bricolage = Bricolage_Grotesque({
  subsets: ["latin"],
  weight: ["500", "600", "700", "800"],
  variable: "--font-display",
  display: "swap",
});

const dmSans = DM_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-sans",
  display: "swap",
});

const notoDevanagari = Noto_Sans_Devanagari({
  subsets: ["devanagari", "latin"],
  weight: ["500", "700"],
  variable: "--font-devanagari",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-mono",
  display: "swap",
});

const montserrat = Montserrat({
  subsets: ["latin"],
  weight: ["400", "700", "800", "900"],
  variable: "--font-tpl-montserrat",
  display: "swap",
});

const inter = Inter({
  subsets: ["latin"],
  weight: ["700"],
  variable: "--font-tpl-inter",
  display: "swap",
});

const anton = Anton({
  subsets: ["latin"],
  weight: ["400"],
  variable: "--font-tpl-anton",
  display: "swap",
});

const bebas = Bebas_Neue({
  subsets: ["latin"],
  weight: ["400"],
  variable: "--font-tpl-bebas",
  display: "swap",
});

const luckiest = Luckiest_Guy({
  subsets: ["latin"],
  weight: ["400"],
  variable: "--font-tpl-luckiest",
  display: "swap",
});

const playfair = Playfair_Display({
  subsets: ["latin"],
  weight: ["700"],
  variable: "--font-tpl-playfair",
  display: "swap",
});

const dmSerif = DM_Serif_Display({
  subsets: ["latin"],
  weight: ["400"],
  variable: "--font-tpl-dmserif",
  display: "swap",
});

const rockSalt = Rock_Salt({
  subsets: ["latin"],
  weight: ["400"],
  variable: "--font-tpl-rocksalt",
  display: "swap",
});

const poppins = Poppins({
  subsets: ["latin"],
  weight: ["700", "800"],
  variable: "--font-tpl-poppins",
  display: "swap",
});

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
  const fontVars = [
    bricolage.variable,
    dmSans.variable,
    notoDevanagari.variable,
    jetbrainsMono.variable,
    montserrat.variable,
    inter.variable,
    anton.variable,
    bebas.variable,
    luckiest.variable,
    playfair.variable,
    dmSerif.variable,
    rockSalt.variable,
    poppins.variable,
  ].join(" ");

  return (
    <html lang="en" className={fontVars}>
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
