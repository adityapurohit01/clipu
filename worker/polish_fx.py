"""Wave 3 Polish FX Engine: 1.07x Dynamic Punch-In Zooms, Cue-Synced CC0 SFX, Auto-Ducked Music Beds, and B-Roll Overlay Helpers."""

from __future__ import annotations

import json
import logging
import math
import shutil
import struct
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

VALID_MUSIC_BEDS = ("none", "auto", "lofi_podcast", "tech_minimal", "cinematic_tension")

SFX_SPECS: dict[str, dict[str, object]] = {
    "whoosh_soft": {
        "file": "whoosh_soft.wav",
        "license": "CC0-1.0",
        "category": "sfx",
        "description": "Soft air whoosh transition cue (0.45s)",
        "duration_sec": 0.45,
        "kind": "whoosh",
    },
    "pop_crisp": {
        "file": "pop_crisp.wav",
        "license": "CC0-1.0",
        "category": "sfx",
        "description": "Crisp percussive pop cue (0.14s)",
        "duration_sec": 0.14,
        "kind": "pop",
    },
    "riser_hook": {
        "file": "riser_hook.wav",
        "license": "CC0-1.0",
        "category": "sfx",
        "description": "Subtle opening hook riser cue (0.85s)",
        "duration_sec": 0.85,
        "kind": "riser",
    },
    "subtle_hit": {
        "file": "subtle_hit.wav",
        "license": "CC0-1.0",
        "category": "sfx",
        "description": "Warm low sub hit cue (0.35s)",
        "duration_sec": 0.35,
        "kind": "hit",
    },
}

MUSIC_BED_SPECS: dict[str, dict[str, object]] = {
    "lofi_podcast": {
        "file": "lofi_podcast_bed.mp3",
        "license": "CC0-1.0",
        "category": "music",
        "description": "Warm lo-fi podcast ambient chord bed (8.0s seamless loop)",
        "duration_sec": 8.0,
        "freqs": [220.0, 277.18, 329.63, 415.30],
    },
    "tech_minimal": {
        "file": "tech_minimal_bed.mp3",
        "license": "CC0-1.0",
        "category": "music",
        "description": "Clean minimal electronic pulse bed (8.0s seamless loop)",
        "duration_sec": 8.0,
        "freqs": [196.0, 246.94, 293.66, 392.0],
    },
    "cinematic_tension": {
        "file": "cinematic_tension_bed.mp3",
        "license": "CC0-1.0",
        "category": "music",
        "description": "Low cinematic ambient drone bed (8.0s seamless loop)",
        "duration_sec": 8.0,
        "freqs": [130.81, 196.0, 233.08],
    },
}


def _write_stereo_wav(path: Path, samples: list[int], sample_rate: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _synth_sfx_samples(kind: str, duration_sec: float, sample_rate: int = 48000) -> list[int]:
    n = max(1, int(round(duration_sec * sample_rate)))
    out: list[int] = []
    seed = 0x13579BDF
    for i in range(n):
        t = i / sample_rate
        u = i / max(1, n - 1)
        if kind == "whoosh":
            seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
            noise = ((seed >> 16) / 32768.0) - 1.0
            env = math.sin(math.pi * u) ** 1.6
            tone = math.sin(2.0 * math.pi * (180.0 + 520.0 * u) * t)
            val = 0.28 * env * (0.55 * noise + 0.45 * tone)
        elif kind == "pop":
            env = math.exp(-28.0 * u) * (1.0 - math.exp(-40.0 * u))
            freq = 680.0 * math.exp(-3.2 * u) + 140.0
            val = 0.55 * env * math.sin(2.0 * math.pi * freq * t)
        elif kind == "riser":
            env = (u ** 1.8) * math.exp(-4.5 * max(0.0, u - 0.85))
            freq = 160.0 * (2.0 ** (2.1 * u))
            val = 0.32 * env * math.sin(2.0 * math.pi * freq * t)
        else:
            env = math.exp(-7.5 * u)
            freq = 110.0 * math.exp(-1.8 * u) + 48.0
            val = 0.52 * env * math.sin(2.0 * math.pi * freq * t)
        pcm = max(-32767, min(32767, int(val * 32767.0)))
        out.append(pcm)
        out.append(pcm)
    return out


def _synth_music_bed_samples(freqs: list[float], duration_sec: float, sample_rate: int = 48000) -> list[int]:
    n = max(1, int(round(duration_sec * sample_rate)))
    out: list[int] = []
    for i in range(n):
        t = i / sample_rate
        fade_in = min(1.0, t / 0.06)
        fade_out = min(1.0, max(0.0, (duration_sec - t) / 0.06))
        lfo = 0.72 + 0.28 * math.sin(2.0 * math.pi * 0.25 * t)
        chord = sum(math.sin(2.0 * math.pi * f * t) for f in freqs) / max(1, len(freqs))
        val = 0.18 * fade_in * fade_out * lfo * chord
        pcm = max(-32767, min(32767, int(val * 32767.0)))
        out.append(pcm)
        out.append(pcm)
    return out


def ensure_cc0_audio_assets(audio_dir: Path | None = None) -> Path:
    """Create manifest.json, LICENSES.txt, and bundled CC0 WAV/MP3 files idempotently."""
    target_dir = audio_dir or get_settings().assets_audio_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    for _key, spec in SFX_SPECS.items():
        p = target_dir / str(spec["file"])
        if not p.exists() or p.stat().st_size == 0:
            samples = _synth_sfx_samples(str(spec["kind"]), float(spec["duration_sec"]))  # type: ignore[arg-type]
            _write_stereo_wav(p, samples)

    ffmpeg_bin = shutil.which("ffmpeg")
    for key, spec in MUSIC_BED_SPECS.items():
        mp3_path = target_dir / str(spec["file"])
        if mp3_path.exists() and mp3_path.stat().st_size > 0:
            continue
        tmp_wav = target_dir / f"._tmp_{key}.wav"
        samples = _synth_music_bed_samples(list(spec["freqs"]), float(spec["duration_sec"]))  # type: ignore[arg-type]
        _write_stereo_wav(tmp_wav, samples)
        if ffmpeg_bin:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(tmp_wav),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "128k",
                    "-ar",
                    "48000",
                    str(mp3_path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode == 0 and mp3_path.exists():
                tmp_wav.unlink(missing_ok=True)
                continue
        tmp_wav.replace(mp3_path)

    manifest_data = {
        "schema_version": "1.0",
        "license": "CC0-1.0 (Creative Commons Zero Universal)",
        "sfx": {
            k: {
                "file": v["file"],
                "license": v["license"],
                "description": v["description"],
                "duration_sec": v["duration_sec"],
            }
            for k, v in SFX_SPECS.items()
        },
        "music_beds": {
            k: {
                "file": v["file"],
                "license": v["license"],
                "description": v["description"],
                "duration_sec": v["duration_sec"],
            }
            for k, v in MUSIC_BED_SPECS.items()
        },
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    (target_dir / "LICENSES.txt").write_text(
        "Clipu Bundled Audio Assets (assets/audio/)\n"
        "All bundled SFX and background music beds are licensed under CC0-1.0 (Public Domain).\n"
        "You may drop custom CC0 .wav / .mp3 replacements matching the filenames in manifest.json.\n",
        encoding="utf-8",
    )
    return target_dir


@dataclass
class SfxCue:
    sfx_key: str
    time_sec: float
    path: Path


@dataclass
class AudioFxPlan:
    input_args: list[str] = field(default_factory=list)
    filter_lines: list[str] = field(default_factory=list)
    output_label: str = ""
    next_input_idx: int = 0


def load_audio_manifest(audio_dir: Path | None = None) -> dict[str, Any]:
    target = ensure_cc0_audio_assets(audio_dir or get_settings().assets_audio_dir)
    manifest_file = target / "manifest.json"
    if manifest_file.exists():
        return json.loads(manifest_file.read_text(encoding="utf-8"))
    return {"sfx": {}, "music_beds": {}}


def resolve_music_bed_path(
    music_bed: str | None,
    *,
    arc_type: str = "insight",
    audio_dir: Path | None = None,
) -> Path | None:
    choice = (music_bed or "none").strip().lower()
    if not choice or choice == "none":
        return None
    if choice == "auto":
        if arc_type in ("debate", "scene"):
            choice = "cinematic_tension"
        elif arc_type in ("insight",):
            choice = "tech_minimal"
        else:
            choice = "lofi_podcast"

    target = ensure_cc0_audio_assets(audio_dir or get_settings().assets_audio_dir)
    manifest = load_audio_manifest(target)
    entry = (manifest.get("music_beds") or {}).get(choice)
    if not entry:
        return None
    p = target / str(entry["file"])
    return p if p.exists() and p.stat().st_size > 0 else None


def build_punch_zoom_intervals(
    *,
    clip_duration_sec: float,
    depth_beats: Sequence[Any] = (),
    jump_cut_times: Sequence[float] = (),
    broll_beats: Sequence[Any] = (),
    max_zooms: int = 6,
) -> list[tuple[float, float]]:
    """Select up to 4-6 clean 1.0x -> 1.07x center punch-in intervals (non-overlapping with B-roll)."""
    dur = max(0.5, float(clip_duration_sec))
    if dur < 2.2:
        return []

    broll_spans = [
        (float(getattr(b, "start_sec", 0.0)), float(getattr(b, "end_sec", 0.0)))
        for b in broll_beats
        if getattr(b, "enabled", True)
    ]

    def _overlaps_broll(s: float, e: float) -> bool:
        return any(not (e <= bs + 0.1 or s >= be - 0.1) for bs, be in broll_spans)

    candidates: list[tuple[float, float]] = []
    # 1. Depth beat entrances (punch-in emphasis behind speaker)
    for beat in depth_beats:
        bs = max(0.0, float(getattr(beat, "start_sec", 0.0)))
        be = min(dur, float(getattr(beat, "end_sec", bs + 2.0)))
        span = min(2.6, max(1.4, be - bs))
        s = round(bs, 3)
        e = round(min(dur, s + span), 3)
        if e - s >= 1.0 and not _overlaps_broll(s, e):
            candidates.append((s, e))

    # 2. Jump-cut / shot-boundary punch-ins
    for jt in jump_cut_times:
        s = round(max(0.2, float(jt)), 3)
        e = round(min(dur, s + 1.8), 3)
        if e - s >= 1.0 and not _overlaps_broll(s, e):
            candidates.append((s, e))

    # 3. Periodic retention punch-in every ~11s on long stretches without a zoom
    cursor = 6.5
    while cursor + 1.8 < dur and len(candidates) < max_zooms * 2:
        s = round(cursor, 3)
        e = round(min(dur, s + 1.8), 3)
        if not _overlaps_broll(s, e):
            candidates.append((s, e))
        cursor += 11.0

    candidates.sort(key=lambda iv: iv[0])
    chosen: list[tuple[float, float]] = []
    for s, e in candidates:
        if len(chosen) >= max_zooms:
            break
        if chosen and s < chosen[-1][1] + 2.2:
            continue
        chosen.append((s, e))
    return chosen


def build_punch_zoom_filter_lines(
    in_label: str,
    out_label: str,
    zoom_intervals: Sequence[tuple[float, float]],
    *,
    out_w: int = 1080,
    out_h: int = 1920,
    zoom_scale: float = 1.07,
) -> list[str]:
    """Build single-pass 1.0x -> 1.07x center punch-in filtergraph lines keeping text_layout coords aligned."""
    if not zoom_intervals:
        return [f"[{in_label}]null[{out_label}]"]

    sw = int(round(out_w * zoom_scale))
    sh = int(round(out_h * zoom_scale))
    # Even dimensions for yuv420p compatibility
    if sw % 2 == 1:
        sw += 1
    if sh % 2 == 1:
        sh += 1
    enable_expr = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in zoom_intervals)
    return [
        f"[{in_label}]split=2[pz_base][pz_src]",
        f"[pz_src]scale={sw}:{sh}:flags=lanczos,crop={out_w}:{out_h}[pz_zoomed]",
        f"[pz_base][pz_zoomed]overlay=x=0:y=0:enable='{enable_expr}'[{out_label}]",
    ]


def build_broll_overlay_filters(
    *,
    in_label: str,
    out_label: str,
    broll_items: Sequence[tuple[Any, Path]],
    first_input_idx: int,
    out_fps: float = 30.0,
    out_w: int = 1080,
    out_h: int = 1920,
) -> tuple[list[str], list[str], int]:
    """Composite downloaded B-roll clips under foreground captions using time-shifted setpts."""
    if not broll_items:
        return [f"[{in_label}]null[{out_label}]"], [], first_input_idx

    input_args: list[str] = []
    lines: list[str] = []
    cur_label = in_label
    cur_idx = first_input_idx

    for idx, (beat, local_mp4) in enumerate(broll_items):
        s_t = max(0.0, float(getattr(beat, "start_sec", 0.0)))
        e_t = max(s_t + 0.4, float(getattr(beat, "end_sec", s_t + 3.0)))
        dur = round(e_t - s_t, 3)
        # Loop B-roll cleanly if shorter than cutaway window and shift PTS to s_t
        input_args.extend(["-stream_loop", "-1", "-t", f"{dur + 0.25:.3f}", "-i", str(local_mp4)])
        br_lbl = f"br_scaled_{idx}"
        next_lbl = out_label if idx == len(broll_items) - 1 else f"br_comp_{idx}"
        lines.append(
            f"[{cur_idx}:v]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},fps={out_fps:.3f},setsar=1,"
            f"setpts=PTS-STARTPTS+{s_t:.3f}/TB[{br_lbl}]"
        )
        lines.append(
            f"[{cur_label}][{br_lbl}]overlay=x=0:y=0:eof_action=pass:enable='between(t,{s_t:.3f},{e_t:.3f})'[{next_lbl}]"
        )
        cur_label = next_lbl
        cur_idx += 1

    return lines, input_args, cur_idx


def collect_sfx_cues(
    *,
    clip_duration_sec: float,
    enable_sfx: bool,
    depth_beats: Sequence[Any] = (),
    broll_beats: Sequence[Any] = (),
    zoom_intervals: Sequence[tuple[float, float]] = (),
    audio_dir: Path | None = None,
    max_cues: int = 8,
) -> list[SfxCue]:
    if not enable_sfx:
        return []
    target = ensure_cc0_audio_assets(audio_dir or get_settings().assets_audio_dir)
    manifest = load_audio_manifest(target)
    sfx_map = manifest.get("sfx") or {}

    def _path_for(key: str) -> Path | None:
        entry = sfx_map.get(key)
        if not entry:
            return None
        p = target / str(entry["file"])
        return p if p.exists() and p.stat().st_size > 0 else None

    cues: list[SfxCue] = []
    # 0.0s hook riser
    if p_riser := _path_for("riser_hook"):
        cues.append(SfxCue(sfx_key="riser_hook", time_sec=0.0, path=p_riser))

    # Depth beat entrances -> crisp whoosh
    if p_whoosh := _path_for("whoosh_soft"):
        for beat in depth_beats:
            bs = max(0.0, float(getattr(beat, "start_sec", 0.0)))
            if bs > 0.25 and bs < clip_duration_sec - 0.3:
                cues.append(SfxCue(sfx_key="whoosh_soft", time_sec=bs, path=p_whoosh))

    # B-roll cutaway entrances -> crisp pop
    if p_pop := _path_for("pop_crisp"):
        for b in broll_beats:
            if not getattr(b, "enabled", True):
                continue
            bs = max(0.0, float(getattr(b, "start_sec", 0.0)))
            if bs > 0.25 and bs < clip_duration_sec - 0.3:
                cues.append(SfxCue(sfx_key="pop_crisp", time_sec=bs, path=p_pop))

    # Subtle hits on remaining punch-in zoom starts not already covered by another cue
    if p_hit := _path_for("subtle_hit"):
        for zs, _ze in zoom_intervals:
            if zs > 0.35 and zs < clip_duration_sec - 0.3:
                cues.append(SfxCue(sfx_key="subtle_hit", time_sec=zs, path=p_hit))

    cues.sort(key=lambda c: c.time_sec)
    deduped: list[SfxCue] = []
    for cue in cues:
        if len(deduped) >= max_cues:
            break
        if deduped and abs(cue.time_sec - deduped[-1].time_sec) < 0.7:
            continue
        deduped.append(cue)
    return deduped


def build_audio_vacuum_volume_expr(
    audio_vacuums: Sequence[Any],
    fade_sec: float = 0.12,
) -> str:
    """Build FFmpeg volume expression muting background music bed to 0.0 with 120ms fade ramps."""
    ivs: list[tuple[float, float]] = []
    for v in audio_vacuums or ():
        s = float(v.get("start", 0.0) if isinstance(v, dict) else getattr(v, "start", 0.0))
        e = float(v.get("end", 0.0) if isinstance(v, dict) else getattr(v, "end", 0.0))
        if e > s + 0.15:
            ivs.append((round(max(0.0, s), 3), round(e, 3)))
    if not ivs:
        return "1.0"

    f = max(0.02, float(fade_sec))
    factors: list[str] = []
    for s, e in ivs:
        # 1.0 outside [s-f, e+f]; linear ramp down over [s-f, s]; 0.0 inside [s, e]; linear ramp up over [e, e+f]
        in_lo = max(0.0, s - f)
        out_hi = e + f
        ramp_down = f"(({s:.3f}-t)/{f:.3f})"
        ramp_up = f"((t-{e:.3f})/{f:.3f})"
        term = (
            f"if(between(t,{s:.3f},{e:.3f}),0,"
            f"if(between(t,{in_lo:.3f},{s:.3f}),{ramp_down},"
            f"if(between(t,{e:.3f},{out_hi:.3f}),{ramp_up},1)))"
        )
        factors.append(term)
    return "*".join(factors)


def build_audio_fx_filtergraph(
    *,
    voice_in_label: str,
    out_label: str,
    clip_duration_sec: float,
    first_input_idx: int,
    sfx_cues: Sequence[SfxCue] = (),
    music_bed_path: Path | None = None,
    sfx_volume: float = 0.35,
    music_volume: float = 0.14,
    audio_vacuums: Sequence[Any] = (),
) -> AudioFxPlan:
    """Build single-pass FFmpeg audio filtergraph for cue SFX (adelay+amix) and auto-ducked music (sidechaincompress)."""
    if not sfx_cues and music_bed_path is None:
        return AudioFxPlan(
            input_args=[],
            filter_lines=[f"[{voice_in_label}]aformat=sample_rates=48000:channel_layouts=stereo[{out_label}]"],
            output_label=out_label,
            next_input_idx=first_input_idx,
        )

    dur = max(0.5, float(clip_duration_sec))
    input_args: list[str] = []
    lines: list[str] = []
    cur_idx = first_input_idx

    # Normalize voice bus to stereo 48 kHz
    voice_bus = "afx_voice_bus"
    lines.append(f"[{voice_in_label}]aformat=sample_rates=48000:channel_layouts=stereo[{voice_bus}]")

    # 1. Optional Auto-Ducked Background Music Bed via sidechaincompress + Audio Vacuum mutes
    voice_plus_music = voice_bus
    if music_bed_path is not None and music_bed_path.exists():
        input_args.extend(["-stream_loop", "-1", "-t", f"{dur:.3f}", "-i", str(music_bed_path)])
        bed_idx = cur_idx
        cur_idx += 1
        vac_expr = build_audio_vacuum_volume_expr(audio_vacuums, fade_sec=0.12)
        vac_filter = f",volume='{vac_expr}':eval=frame" if vac_expr != "1.0" else ""
        lines.append(
            f"[{bed_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={music_volume:.2f}{vac_filter}[afx_bed_raw]"
        )
        lines.append(f"[{voice_bus}]asplit=2[afx_v_mix][afx_v_sc]")
        lines.append(
            "[afx_bed_raw][afx_v_sc]sidechaincompress=threshold=0.02:ratio=6:attack=25:release=350[afx_bed_ducked]"
        )
        lines.append(
            "[afx_v_mix][afx_bed_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[afx_vm]"
        )
        voice_plus_music = "afx_vm"

    # 2. Optional Cue-Synced SFX (adelay + volume=0.35 + amix)
    if sfx_cues:
        sfx_labels: list[str] = []
        for idx, cue in enumerate(sfx_cues):
            input_args.extend(["-i", str(cue.path)])
            delay_ms = max(0, int(round(cue.time_sec * 1000)))
            lbl = f"afx_sfx_{idx}"
            delay_filter = f"adelay={delay_ms}|{delay_ms}," if delay_ms > 0 else ""
            lines.append(
                f"[{cur_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"{delay_filter}volume={sfx_volume:.2f}[{lbl}]"
            )
            sfx_labels.append(f"[{lbl}]")
            cur_idx += 1

        total_inputs = 1 + len(sfx_labels)
        joined = f"[{voice_plus_music}]" + "".join(sfx_labels)
        lines.append(
            f"{joined}amix=inputs={total_inputs}:duration=first:dropout_transition=0:normalize=0[{out_label}]"
        )
    else:
        lines.append(f"[{voice_plus_music}]anull[{out_label}]")

    return AudioFxPlan(
        input_args=input_args,
        filter_lines=lines,
        output_label=out_label,
        next_input_idx=cur_idx,
    )
