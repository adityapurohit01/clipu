import { NextResponse } from "next/server";

const ALLOWED_YT_HOSTS = new Set([
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
  "youtu.be",
  "www.youtube-nocookie.com",
]);

function extractYouTubeId(parsed: URL): string | null {
  if (parsed.hostname === "youtu.be") {
    const id = parsed.pathname.replace(/^\//, "").split("/")[0];
    return id || null;
  }
  const v = parsed.searchParams.get("v");
  if (v) return v;
  const parts = parsed.pathname.split("/").filter(Boolean);
  if (parts.length >= 2 && ["shorts", "live", "embed"].includes(parts[0])) {
    return parts[1];
  }
  return null;
}

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const rawUrl = (searchParams.get("url") || "").trim();
  if (!rawUrl) {
    return NextResponse.json({ error: "Missing url parameter" }, { status: 400 });
  }

  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return NextResponse.json({ error: "Invalid YouTube URL" }, { status: 400 });
  }

  if (
    !["http:", "https:"].includes(parsed.protocol) ||
    !ALLOWED_YT_HOSTS.has(parsed.hostname.toLowerCase())
  ) {
    return NextResponse.json({ error: "Only public YouTube URLs are supported" }, { status: 400 });
  }

  const videoId = extractYouTubeId(parsed);
  if (!videoId) {
    return NextResponse.json({ error: "Could not detect a YouTube video ID in URL" }, { status: 400 });
  }

  const normalizedUrl = `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`;

  try {
    const oembedUrl = `https://www.youtube.com/oembed?url=${encodeURIComponent(normalizedUrl)}&format=json`;
    const res = await fetch(oembedUrl, {
      signal: AbortSignal.timeout(6000),
      headers: { Accept: "application/json" },
    });
    if (!res.ok) {
      return NextResponse.json(
        { error: `YouTube could not load metadata for this video (${res.status}).` },
        { status: 404 }
      );
    }
    const data = (await res.json()) as {
      title?: string;
      author_name?: string;
      thumbnail_url?: string;
    };
    return NextResponse.json({
      ok: true,
      video_id: videoId,
      title: data.title || "",
      author_name: data.author_name || "",
      thumbnail_url: data.thumbnail_url || `https://i.ytimg.com/vi/${videoId}/hqdefault.jpg`,
    });
  } catch (err) {
    return NextResponse.json(
      { error: err instanceof Error ? err.message : "Failed to fetch YouTube metadata" },
      { status: 502 }
    );
  }
}
