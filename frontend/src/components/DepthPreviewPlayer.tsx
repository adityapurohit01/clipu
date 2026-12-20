"use client";

import { MutableRefObject, useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, Volume2, VolumeX } from "lucide-react";
import {
  CaptionTemplateSpec,
  DepthHeroBeat,
  DepthRenderMode,
  SceneLayoutMap,
  TextLayoutConfig,
  WatermarkRect,
} from "@/types/manifest";
import { InteractiveItemKind, InteractiveStageOverlay } from "@/components/InteractiveStageOverlay";

interface DepthPreviewPlayerProps {
  depthProxyUrl?: string | null;
  cleanVideoUrl?: string | null;
  fallbackVideoUrl: string;
  isDepthTemplate: boolean;
  template?: CaptionTemplateSpec | null;
  templates?: CaptionTemplateSpec[];
  variant?: "monument" | "kumar";
  beats: DepthHeroBeat[];
  heroYOffset: number;
  heroScale: number;
  choke: number;
  feather: number;
  depthRenderMode: DepthRenderMode;
  showSafeZones: boolean;
  showPersonMap?: boolean;
  interactiveEditMode?: boolean;
  textLayout?: TextLayoutConfig | null;
  sceneLayoutMap?: SceneLayoutMap | null;
  selectedItemId?: string | null;
  onSelectItem?: (id: string, kind: InteractiveItemKind) => void;
  onUpdateCuePosition?: (id: string, kind: InteractiveItemKind, xPx: number, yPx: number) => void;
  onBeginDrag?: () => void;
  onEndDrag?: () => void;
  isWatermarked?: boolean;
  watermarkRect?: WatermarkRect | null;
  renderState?: string;
  durationSecHint?: number;
  compactStageClassName?: string;
  brandOverrides?: {
    font_name?: string;
    primary_hex?: string;
    active_hex?: string;
    outline?: number;
  };
  isMuted: boolean;
  onToggleMute: () => void;
  fallbackVideoRef?: MutableRefObject<HTMLVideoElement | null>;
}

const VERT_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const FRAG_SRC = `#version 300 es
precision mediump float;
uniform sampler2D u_video;
uniform sampler2D u_text;
uniform float u_choke;
uniform float u_feather;
uniform int u_front_only;
in vec2 v_uv;
out vec4 outColor;

void main() {
  vec2 rgb_uv = vec2(v_uv.x, clamp(v_uv.y * 0.5, 0.001, 0.499));
  vec2 matte_uv = vec2(v_uv.x, clamp(v_uv.y * 0.5 + 0.5, 0.501, 0.999));

  vec3 rgb = texture(u_video, rgb_uv).rgb;
  float raw_matte = texture(u_video, matte_uv).r;
  vec4 hero = texture(u_text, v_uv);

  if (u_front_only == 1) {
    vec3 comp = mix(rgb, hero.rgb, hero.a);
    outColor = vec4(comp, 1.0);
    return;
  }

  float thresh = clamp(0.5 - u_choke * 0.045, 0.08, 0.92);
  float feather_w = max(0.015, u_feather * 0.045);
  float alpha = smoothstep(thresh - feather_w, thresh + feather_w, raw_matte);

  vec3 behind = mix(rgb, hero.rgb, hero.a);
  vec3 comp = mix(behind, rgb, alpha);
  outColor = vec4(comp, 1.0);
}`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

function containsDevanagari(text: string): boolean {
  return /[\u0900-\u097F]/.test(text);
}

function formatScrubTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

export function DepthPreviewPlayer({
  depthProxyUrl,
  cleanVideoUrl,
  fallbackVideoUrl,
  isDepthTemplate,
  template,
  templates = [],
  variant = "monument",
  beats,
  heroYOffset,
  heroScale,
  choke,
  feather,
  depthRenderMode,
  showSafeZones,
  showPersonMap = false,
  interactiveEditMode = false,
  textLayout = null,
  sceneLayoutMap = null,
  selectedItemId = null,
  onSelectItem,
  onUpdateCuePosition,
  onBeginDrag,
  onEndDrag,
  isWatermarked = false,
  watermarkRect = null,
  renderState,
  durationSecHint = 0,
  compactStageClassName = "",
  brandOverrides,
  isMuted,
  onToggleMute,
  fallbackVideoRef,
}: DepthPreviewPlayerProps) {
  const internalVideoRef = useRef<HTMLVideoElement | null>(null);
  const videoElRef = fallbackVideoRef || internalVideoRef;
  const proxyVideoRef = useRef<HTMLVideoElement | null>(null);
  const audioSyncRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const textCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [webglReady, setWebglReady] = useState(true);
  const [hasWebglFrame, setHasWebglFrame] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [mediaDuration, setMediaDuration] = useState(durationSecHint || 0);

  // When baked_current and user isn't actively dragging overlays, play the real baked MP4 directly for 1:1 WYSIWYG.
  const showBakedDirectly = renderState === "baked_current" && !interactiveEditMode;
  const useWebglComposite = Boolean(
    depthProxyUrl && isDepthTemplate && webglReady && !showBakedDirectly
  );
  const activeStandardVideoUrl =
    !showBakedDirectly && cleanVideoUrl ? cleanVideoUrl : fallbackVideoUrl || cleanVideoUrl;

  // Latest live shader & text parameters without tearing down GL context
  const liveRef = useRef({
    choke,
    feather,
    depthRenderMode,
    beats,
    textLayout,
    interactiveEditMode,
    heroYOffset,
    heroScale,
    template,
    variant,
    brandOverrides,
  });
  liveRef.current = {
    choke,
    feather,
    depthRenderMode,
    beats,
    textLayout,
    interactiveEditMode,
    heroYOffset,
    heroScale,
    template,
    variant,
    brandOverrides,
  };

  const activeBeatText = useMemo(() => {
    const active = beats.find(
      (b) => !b.promote_to_front && currentTime >= b.start_sec && currentTime <= b.end_sec
    );
    if (active) return active.text;
    const first = beats.find((b) => !b.promote_to_front);
    return currentTime < 0.08 && first ? first.text : "";
  }, [beats, currentTime]);

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setWebglReady(true);
    setHasWebglFrame(false);
    setMediaDuration(durationSecHint || 0);
    audioSyncRef.current?.pause();
  }, [depthProxyUrl, fallbackVideoUrl, durationSecHint]);

  useEffect(() => {
    const hasFallbackAudio = Boolean(useWebglComposite && fallbackVideoUrl);
    if (proxyVideoRef.current) {
      proxyVideoRef.current.muted = hasFallbackAudio ? true : isMuted;
    }
    if (audioSyncRef.current) {
      audioSyncRef.current.muted = isMuted;
    }
    if (videoElRef.current) {
      videoElRef.current.muted = isMuted;
    }
  }, [isMuted, useWebglComposite, fallbackVideoUrl, videoElRef]);

  useEffect(() => {
    if (!useWebglComposite) return;
    const video = proxyVideoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const gl = canvas.getContext("webgl2", { premultipliedAlpha: false });
    if (!gl) {
      setWebglReady(false);
      return;
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      setWebglReady(false);
      return;
    }
    const prog = gl.createProgram();
    if (!prog) {
      setWebglReady(false);
      return;
    }
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      setWebglReady(false);
      return;
    }

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW
    );
    const posLoc = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

    const videoTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, videoTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    const textTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, textTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    if (!textCanvasRef.current) {
      const tc = document.createElement("canvas");
      tc.width = 720;
      tc.height = 1280;
      textCanvasRef.current = tc;
    }

    const uVideo = gl.getUniformLocation(prog, "u_video");
    const uText = gl.getUniformLocation(prog, "u_text");
    const uChoke = gl.getUniformLocation(prog, "u_choke");
    const uFeather = gl.getUniformLocation(prog, "u_feather");
    const uFrontOnly = gl.getUniformLocation(prog, "u_front_only");

    let cancelled = false;
    let rafId = 0;
    let vfcId = 0;
    let lastTextSignature = "";
    let markedFirstFrame = false;

    const renderFrame = () => {
      if (cancelled || !video || !canvas) return;
      if (video.readyState < 2) return;
      const t = video.currentTime || 0;
      setCurrentTime(t);
      if (Number.isFinite(video.duration) && video.duration > 0) {
        setMediaDuration(video.duration);
      }

      const audioEl = audioSyncRef.current;
      if (audioEl) {
        if (!video.paused) {
          if (audioEl.paused) {
            audioEl.currentTime = t;
            void audioEl.play().catch(() => undefined);
          } else if (audioEl.readyState >= 2 && Math.abs(audioEl.currentTime - t) > 0.18) {
            audioEl.currentTime = t;
          }
        } else if (!audioEl.paused) {
          audioEl.pause();
        }
      }

      const st = liveRef.current;
      const tlBeat =
        st.interactiveEditMode && st.textLayout?.depth_beats?.length
          ? st.textLayout.depth_beats.find(
              (b) => !b.promote_to_front && t >= b.start_sec && t <= b.end_sec
            ) ||
            (t < 0.08
              ? st.textLayout.depth_beats.find((b) => !b.promote_to_front)
              : undefined)
          : undefined;

      const beat =
        st.beats.find(
          (b) => !b.promote_to_front && t >= b.start_sec && t <= b.end_sec
        ) || (t < 0.08 ? st.beats.find((b) => !b.promote_to_front) : undefined);

      const beatTxt = tlBeat ? tlBeat.lines.join(" ") : beat ? beat.text : "";
      const dev = containsDevanagari(beatTxt);
      const tpl = st.template;
      const vCfg = tpl?.depth?.variants?.[st.variant] || {};
      const defaultHeroFont = dev
        ? vCfg.devanagari_hero_font || tpl?.depth?.devanagari_hero_font || "Noto Sans Devanagari"
        : vCfg.latin_hero_font || tpl?.depth?.latin_hero_font || "Anton";
      const fontName = (!dev && st.brandOverrides?.font_name) || defaultHeroFont;
      const heroColor =
        st.brandOverrides?.active_hex ||
        vCfg.accent_hex ||
        tpl?.depth?.hero_colors_hex?.[0] ||
        "#FEF08A";
      const outlinePx = st.brandOverrides?.outline ?? 4;
      const baseSize = dev ? 148 : 140;
      const effScale = tlBeat ? tlBeat.scale : st.heroScale;
      const scaledSize = Math.round(baseSize * Math.max(0.5, Math.min(2.0, effScale)));
      const cx = tlBeat ? Math.round((tlBeat.x_px / 1080) * 720) : 360;
      const cy = tlBeat
        ? Math.round((tlBeat.y_px / 1920) * 1280)
        : Math.round((((beat?.y_pos ?? 550) + st.heroYOffset) / 1920) * 1280);
      const rotDeg = tlBeat ? tlBeat.rotation_deg || 0 : 0;

      const sig = `${beatTxt}|${fontName}|${heroColor}|${outlinePx}|${scaledSize}|${cx}|${cy}|${rotDeg}`;
      if (sig !== lastTextSignature && textCanvasRef.current) {
        lastTextSignature = sig;
        const tc = textCanvasRef.current;
        const ctx = tc.getContext("2d");
        if (ctx) {
          ctx.clearRect(0, 0, tc.width, tc.height);
          if (beatTxt) {
            const display = dev ? beatTxt : beatTxt.toUpperCase();
            ctx.save();
            ctx.translate(cx, cy);
            ctx.rotate((rotDeg * Math.PI) / 180);
            ctx.font = `900 ${scaledSize}px "${fontName}", "Noto Sans Devanagari", sans-serif`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.lineJoin = "round";
            if (outlinePx > 0) {
              ctx.strokeStyle = "rgba(0,0,0,0.88)";
              ctx.lineWidth = outlinePx * 2;
              ctx.strokeText(display, 0, 0, tc.width - 64);
            }
            ctx.fillStyle = heroColor;
            ctx.fillText(display, 0, 0, tc.width - 64);
            ctx.restore();
          }
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, textTex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tc);
        }
      }

      try {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, videoTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      } catch {
        setWebglReady(false);
        return;
      }

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(prog);
      gl.uniform1i(uVideo, 0);
      gl.uniform1i(uText, 1);
      gl.uniform1f(uChoke, st.choke);
      gl.uniform1f(uFeather, st.feather);
      gl.uniform1i(uFrontOnly, st.depthRenderMode === "front_only" ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      if (!markedFirstFrame) {
        markedFirstFrame = true;
        setHasWebglFrame(true);
      }
    };

    const onVideoFrameReady = () => {
      if (!cancelled) renderFrame();
    };
    video.addEventListener("loadeddata", onVideoFrameReady);
    video.addEventListener("canplay", onVideoFrameReady);
    video.addEventListener("seeked", onVideoFrameReady);
    if (video.readyState >= 2) {
      renderFrame();
    }

    const rvfcVideo = video as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    };

    if (typeof rvfcVideo.requestVideoFrameCallback === "function") {
      const tickVfc = () => {
        if (cancelled) return;
        renderFrame();
        vfcId = rvfcVideo.requestVideoFrameCallback!(tickVfc);
      };
      vfcId = rvfcVideo.requestVideoFrameCallback(tickVfc);
    }

    const tickRaf = () => {
      if (cancelled) return;
      renderFrame();
      rafId = requestAnimationFrame(tickRaf);
    };
    rafId = requestAnimationFrame(tickRaf);

    return () => {
      cancelled = true;
      video.removeEventListener("loadeddata", onVideoFrameReady);
      video.removeEventListener("canplay", onVideoFrameReady);
      video.removeEventListener("seeked", onVideoFrameReady);
      cancelAnimationFrame(rafId);
      if (vfcId && typeof rvfcVideo.cancelVideoFrameCallback === "function") {
        rvfcVideo.cancelVideoFrameCallback(vfcId);
      }
      gl.deleteTexture(videoTex);
      gl.deleteTexture(textTex);
      gl.deleteBuffer(buf);
      gl.deleteProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    };
  }, [useWebglComposite, depthProxyUrl]);

  function togglePlay() {
    const v = useWebglComposite ? proxyVideoRef.current : videoElRef.current;
    const a = useWebglComposite ? audioSyncRef.current : null;
    if (!v) return;
    if (v.paused) {
      if (a) {
        a.currentTime = v.currentTime || 0;
        a.muted = isMuted;
        void a.play().catch(() => undefined);
      }
      void v.play();
      setIsPlaying(true);
    } else {
      v.pause();
      if (a) a.pause();
      setIsPlaying(false);
    }
  }

  function handleScrub(nextSec: number) {
    const clamped = Math.max(0, Math.min(effectiveDuration || 180, nextSec));
    setCurrentTime(clamped);
    if (useWebglComposite) {
      if (proxyVideoRef.current) proxyVideoRef.current.currentTime = clamped;
      if (audioSyncRef.current) audioSyncRef.current.currentTime = clamped;
    } else if (videoElRef.current) {
      videoElRef.current.currentTime = clamped;
    }
  }

  const effectiveDuration =
    mediaDuration > 0 ? mediaDuration : durationSecHint > 0 ? durationSecHint : 15;
  const scrubPct =
    effectiveDuration > 0
      ? Math.max(0, Math.min(100, (currentTime / effectiveDuration) * 100))
      : 0;

  const shouldRenderOverlay = Boolean(
    (interactiveEditMode && textLayout) ||
      (useWebglComposite && textLayout) ||
      showPersonMap ||
      isWatermarked
  );

  return (
    <div className={`flex flex-col items-center w-full ${compactStageClassName}`}>
      {/* 9:16 Stage Frame */}
      <div className="relative w-full max-w-[330px] aspect-[9/16] overflow-hidden rounded-2xl bg-[#23211E] border border-white/10">
        {useWebglComposite ? (
          <>
            <video
              ref={proxyVideoRef}
              key={depthProxyUrl || "proxy"}
              src={depthProxyUrl || ""}
              crossOrigin="anonymous"
              preload="auto"
              playsInline
              loop
              muted={Boolean(fallbackVideoUrl) || isMuted}
              onLoadedMetadata={(e) => {
                if (Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0) {
                  setMediaDuration(e.currentTarget.duration);
                }
              }}
              onPlay={() => setIsPlaying(true)}
              onPause={() => {
                setIsPlaying(false);
                audioSyncRef.current?.pause();
              }}
              onWaiting={() => {
                audioSyncRef.current?.pause();
              }}
              onPlaying={() => {
                const a = audioSyncRef.current;
                const p = proxyVideoRef.current;
                if (a && p) {
                  a.currentTime = p.currentTime;
                  a.muted = isMuted;
                  void a.play().catch(() => undefined);
                }
              }}
              className="pointer-events-none absolute h-px w-px opacity-0"
            />
            {fallbackVideoUrl && (
              <video
                ref={audioSyncRef}
                key={fallbackVideoUrl}
                src={fallbackVideoUrl}
                playsInline
                loop
                muted={isMuted}
                preload="auto"
                className={
                  hasWebglFrame
                    ? "hidden"
                    : "absolute inset-0 h-full w-full object-cover"
                }
              />
            )}
            <canvas
              ref={canvasRef}
              width={720}
              height={1280}
              onClick={togglePlay}
              className={`relative z-[1] h-full w-full cursor-pointer object-cover ${
                hasWebglFrame ? "opacity-100" : "opacity-0"
              }`}
            />
            <span className="pointer-events-none absolute top-2.5 left-2.5 z-[3] rounded-full bg-[#171614]/80 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[#FEF08A] border border-white/10">
              WebGL2 Live Depth{activeBeatText ? ` • ${activeBeatText}` : ""}
            </span>
          </>
        ) : (
          <video
            ref={videoElRef}
            key={activeStandardVideoUrl ?? "no-video"}
            src={activeStandardVideoUrl ?? undefined}
            preload="auto"
            playsInline
            loop
            muted={isMuted}
            onLoadedMetadata={(e) => {
              if (Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0) {
                setMediaDuration(e.currentTarget.duration);
              }
            }}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime || 0)}
            onClick={togglePlay}
            className="h-full w-full cursor-pointer object-cover"
          />
        )}

        {/* Decoupled Live Interactive Drag-and-Slide + Person Map + Free Watermark Overlay */}
        {shouldRenderOverlay && (
          <div className="absolute inset-0 z-[4] pointer-events-none">
            <InteractiveStageOverlay
              currentTime={currentTime}
              duration={effectiveDuration}
              interactiveEditMode={Boolean(interactiveEditMode && textLayout)}
              showLayoutPreview={useWebglComposite || (!showBakedDirectly && Boolean(cleanVideoUrl))}
              textLayout={textLayout}
              sceneLayoutMap={sceneLayoutMap}
              templates={templates}
              selectedItemId={selectedItemId}
              onSelectItem={onSelectItem}
              onUpdateCuePosition={onUpdateCuePosition}
              onBeginDrag={onBeginDrag}
              onEndDrag={onEndDrag}
              showPersonZones={showPersonMap}
              isWatermarked={isWatermarked}
              watermarkRect={watermarkRect}
            />
          </div>
        )}

        {/* 2026 Safe-Zone & IG 3:4 Grid Overlay */}
        {showSafeZones && (
          <div className="pointer-events-none absolute inset-0 z-[5]">
            <div
              className="absolute inset-x-[7.4%] border border-dashed border-[#E5B84B]/70 rounded-lg"
              style={{ top: "12.5%", bottom: "12.5%" }}
            >
              <span className="absolute -top-4 left-1 font-mono text-[9px] font-semibold text-[#E5B84B]">
                IG 3:4 Cover Grid
              </span>
            </div>
            <div
              className="absolute border-2 border-[#168457]/85 bg-[#168457]/5 rounded-lg"
              style={{ left: "11.1%", right: "17.8%", top: "15%", bottom: "35%" }}
            >
              <span className="absolute top-1 left-1.5 font-mono text-[9px] font-semibold text-[#168457] bg-[#171614]/75 px-1.5 py-0.5 rounded">
                2026 Safe Zone (y=288..1248)
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Dedicated 44px-Touch Scrubber Bar Directly Beneath Stage (Desktop & Mobile) */}
      <div
        data-testid="video-scrubber-bar"
        className="mt-2 flex w-[min(90vw,340px)] sm:w-full max-w-[360px] items-center gap-1.5 rounded-2xl bg-[#23211E] border border-white/10 px-1.5 py-0.5 text-[#FCFBF8]"
      >
        <button
          type="button"
          onClick={togglePlay}
          aria-label={isPlaying ? "Pause video" : "Play video"}
          className="flex h-[44px] w-[44px] shrink-0 items-center justify-center rounded-xl text-[#FCFBF8] hover:bg-white/10"
        >
          {isPlaying ? (
            <Pause className="h-4 w-4" />
          ) : (
            <Play className="h-4 w-4 fill-current" />
          )}
        </button>

        <span className="shrink-0 font-mono text-[10px] sm:text-[11px] tabular-nums text-[#FCFBF8]/80">
          {formatScrubTime(currentTime)}
        </span>

        {/* 44px touch hit height wrapping the visual track */}
        <div className="relative flex h-[44px] min-w-[96px] flex-1 items-center">
          <div className="pointer-events-none h-1.5 w-full overflow-hidden rounded-full bg-white/15">
            <div
              className="h-full bg-[#E54826]"
              style={{ width: `${scrubPct}%` }}
            />
          </div>
          <input
            type="range"
            min={0}
            max={effectiveDuration}
            step={0.05}
            value={Math.min(effectiveDuration, currentTime)}
            onChange={(e) => handleScrub(parseFloat(e.target.value))}
            aria-label="Seek video timeline"
            className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
          />
        </div>

        <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#FCFBF8]/60">
          {formatScrubTime(effectiveDuration)}
        </span>

        <button
          type="button"
          onClick={onToggleMute}
          aria-label={isMuted ? "Unmute audio" : "Mute audio"}
          className="flex h-[44px] w-[44px] shrink-0 items-center justify-center rounded-xl text-[#FCFBF8] hover:bg-white/10"
        >
          {isMuted ? (
            <VolumeX className="h-4 w-4" />
          ) : (
            <Volume2 className="h-4 w-4" />
          )}
        </button>
      </div>
    </div>
  );
}
