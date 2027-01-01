import { ImageResponse } from "next/og";
import { SITE_NAME } from "@/lib/site";

export const runtime = "nodejs";
export const alt = `${SITE_NAME} — Long Videos to Shorts & Reels Studio`;
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default function OpenGraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          background: "#F5F2EB",
          color: "#181715",
          padding: "56px 64px",
          fontFamily: "sans-serif",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: "14px",
              background: "#FCFBF8",
              border: "2px solid rgba(24,23,21,0.12)",
              borderRadius: "999px",
              padding: "10px 22px",
              fontSize: "24px",
              fontWeight: 700,
            }}
          >
            <div
              style={{
                width: "14px",
                height: "14px",
                borderRadius: "999px",
                background: "#168457",
              }}
            />
            <span>{SITE_NAME} Studio</span>
          </div>
          <div
            style={{
              display: "flex",
              background: "#171614",
              color: "#FACC15",
              borderRadius: "999px",
              padding: "10px 22px",
              fontSize: "20px",
              fontWeight: 700,
            }}
          >
            30 Free Credits • No Monthly Lock-In
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              fontSize: "62px",
              fontWeight: 800,
              lineHeight: 1.08,
              letterSpacing: "-0.03em",
            }}
          >
            <span>Turn long videos into ready-to-post&nbsp;</span>
            <span style={{ color: "#E54826" }}>Shorts &amp; Reels.</span>
          </div>
          <div
            style={{
              display: "flex",
              fontSize: "27px",
              color: "#5E5A53",
              lineHeight: 1.35,
            }}
          >
            Story-complete 9:16 clips • 9 Art-Directed Looks • English, Hindi &amp; Hinglish • -14 LUFS
          </div>
        </div>

        <div
          style={{
            display: "flex",
            gap: "16px",
            fontSize: "20px",
            fontWeight: 600,
            color: "#181715",
          }}
        >
          <div style={{ display: "flex", background: "#EAE5DC", borderRadius: "14px", padding: "10px 18px" }}>
            Aurora • Layercut • Wine • Vox Collage
          </div>
          <div style={{ display: "flex", background: "#EAE5DC", borderRadius: "14px", padding: "10px 18px" }}>
            Premiere &amp; DaVinci NLE Kits
          </div>
          <div style={{ display: "flex", background: "#EAE5DC", borderRadius: "14px", padding: "10px 18px" }}>
            2026 Safe Zones
          </div>
        </div>
      </div>
    ),
    { ...size }
  );
}
