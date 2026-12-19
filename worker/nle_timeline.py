"""Pure-Python Native NLE Timeline Exporters (.otio, _premiere.xml, .fcpxml) using Fraction math."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence
from xml.dom import minidom

from worker.manifest import ClipManifest


def fps_to_fraction(fps: float) -> Fraction:
    """Convert nominal video fps (23.976, 29.97, 30, 59.94, 60) into exact Fraction."""
    val = float(fps or 30.0)
    if abs(val - 29.97) < 0.02:
        return Fraction(30000, 1001)
    if abs(val - 23.976) < 0.02:
        return Fraction(24000, 1001)
    if abs(val - 59.94) < 0.02:
        return Fraction(60000, 1001)
    rounded = int(round(val))
    if abs(val - rounded) < 0.01:
        return Fraction(max(1, rounded), 1)
    return Fraction(val).limit_denominator(1001)


def seconds_to_frame_count(seconds: float, fps_frac: Fraction) -> int:
    """Exact rational conversion from seconds to integer frames (zero float drift)."""
    sec_frac = Fraction(str(max(0.0, round(float(seconds), 6))))
    return int((sec_frac * fps_frac).limit_denominator(10_000_000).__round__())


def _is_ntsc(fps_frac: Fraction) -> bool:
    return fps_frac.denominator == 1001


def _timebase_int(fps_frac: Fraction) -> int:
    return int(round(float(fps_frac)))


def _fcpxml_rational_time(frames: int, fps_frac: Fraction) -> str:
    """Return FCPXML exact rational time string like `1001/30000s` or `300/30s`."""
    if frames == 0:
        return "0s"
    sec_frac = Fraction(frames, 1) / fps_frac
    return f"{sec_frac.numerator}/{sec_frac.denominator}s"


def _fcpxml_frame_duration(fps_frac: Fraction) -> str:
    fd = Fraction(1, 1) / fps_frac
    return f"{fd.numerator}/{fd.denominator}s"


def _pretty_xml(root: ET.Element) -> str:
    raw = ET.tostring(root, encoding="utf-8")
    parsed = minidom.parseString(raw)
    return parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def build_otio_timeline_json(
    *,
    manifest: ClipManifest,
    slug: str,
    duration_sec: float,
    fps: float,
    clean_mp4_name: str,
    luma_matte_mp4_name: str | None = None,
    width: int = 1080,
    height: int = 1920,
) -> str:
    """Generate a spec-compliant OpenTimelineIO (.otio) JSON timeline without C++ opentimelineio."""
    fps_frac = fps_to_fraction(fps)
    rate_num = round(float(fps_frac), 6)
    total_frames = max(1, seconds_to_frame_count(duration_sec, fps_frac))

    def _rt(frames: int) -> dict[str, Any]:
        return {
            "OTIO_SCHEMA": "RationalTime.1",
            "value": float(frames),
            "rate": rate_num,
        }

    def _tr(start_f: int, dur_f: int) -> dict[str, Any]:
        return {
            "OTIO_SCHEMA": "TimeRange.1",
            "start_time": _rt(start_f),
            "duration": _rt(dur_f),
        }

    markers: list[dict[str, Any]] = []
    for idx, beat in enumerate(manifest.depth_hero_beats or [], start=1):
        b0 = seconds_to_frame_count(beat.start_sec, fps_frac)
        b1 = max(b0 + 1, seconds_to_frame_count(beat.end_sec, fps_frac))
        markers.append(
            {
                "OTIO_SCHEMA": "Marker.2",
                "name": f"Depth Beat {idx}: {beat.text}",
                "color": "GREEN",
                "marked_range": _tr(b0, b1 - b0),
                "metadata": {"emphasis": beat.emphasis},
            }
        )

    clean_ref = {
        "OTIO_SCHEMA": "ExternalReference.1",
        "target_url": clean_mp4_name,
        "available_range": _tr(0, total_frames),
        "available_image_bounds": {
            "OTIO_SCHEMA": "Box2d.1",
            "min": {"OTIO_SCHEMA": "V2d.1", "x": 0.0, "y": 0.0},
            "max": {"OTIO_SCHEMA": "V2d.1", "x": float(width), "y": float(height)},
        },
    }

    tracks: list[dict[str, Any]] = [
        {
            "OTIO_SCHEMA": "Track.1",
            "name": "V1 - Clean Plate",
            "kind": "Video",
            "children": [
                {
                    "OTIO_SCHEMA": "Clip.2",
                    "name": clean_mp4_name,
                    "source_range": _tr(0, total_frames),
                    "media_reference": clean_ref,
                    "markers": markers,
                }
            ],
        }
    ]

    if luma_matte_mp4_name:
        matte_ref = {
            "OTIO_SCHEMA": "ExternalReference.1",
            "target_url": luma_matte_mp4_name,
            "available_range": _tr(0, total_frames),
        }
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "name": "V2 - Depth Luma Matte",
                "kind": "Video",
                "children": [
                    {
                        "OTIO_SCHEMA": "Clip.2",
                        "name": luma_matte_mp4_name,
                        "source_range": _tr(0, total_frames),
                        "media_reference": matte_ref,
                        "markers": [],
                    }
                ],
            }
        )

    tracks.append(
        {
            "OTIO_SCHEMA": "Track.1",
            "name": "A1 - Master Audio (-14 LUFS)",
            "kind": "Audio",
            "children": [
                {
                    "OTIO_SCHEMA": "Clip.2",
                    "name": clean_mp4_name,
                    "source_range": _tr(0, total_frames),
                    "media_reference": clean_ref,
                    "markers": [],
                }
            ],
        }
    )

    timeline = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": f"Clipu - {slug}",
        "global_start_time": _rt(0),
        "metadata": {
            "clipu_job_id": manifest.job_id,
            "clipu_clip_id": manifest.clip_id,
            "fps_fraction": f"{fps_frac.numerator}/{fps_frac.denominator}",
            "canvas": f"{width}x{height}",
        },
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": tracks,
        },
    }
    return json.dumps(timeline, indent=2)


def build_premiere_xmeml(
    *,
    manifest: ClipManifest,
    slug: str,
    duration_sec: float,
    fps: float,
    clean_mp4_name: str,
    luma_matte_mp4_name: str | None = None,
    width: int = 1080,
    height: int = 1920,
) -> str:
    """Generate Adobe Premiere Pro / FCP7 XML (xmeml v5) with exact rational NTSC/integer rate."""
    fps_frac = fps_to_fraction(fps)
    tb = _timebase_int(fps_frac)
    ntsc_str = "TRUE" if _is_ntsc(fps_frac) else "FALSE"
    total_frames = max(1, seconds_to_frame_count(duration_sec, fps_frac))

    root = ET.Element("xmeml", version="5")
    seq = ET.SubElement(root, "sequence", id=f"seq_{slug}")
    ET.SubElement(seq, "name").text = f"Clipu_{slug}"
    ET.SubElement(seq, "duration").text = str(total_frames)
    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(tb)
    ET.SubElement(rate, "ntsc").text = ntsc_str

    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    fmt = ET.SubElement(video, "format")
    sc = ET.SubElement(fmt, "samplecharacteristics")
    s_rate = ET.SubElement(sc, "rate")
    ET.SubElement(s_rate, "timebase").text = str(tb)
    ET.SubElement(s_rate, "ntsc").text = ntsc_str
    ET.SubElement(sc, "width").text = str(width)
    ET.SubElement(sc, "height").text = str(height)
    ET.SubElement(sc, "pixelaspectratio").text = "square"

    def _add_video_track(file_id: str, filename: str, include_markers: bool) -> None:
        tr = ET.SubElement(video, "track")
        ci = ET.SubElement(tr, "clipitem", id=f"ci_{file_id}")
        ET.SubElement(ci, "name").text = filename
        ET.SubElement(ci, "duration").text = str(total_frames)
        c_rate = ET.SubElement(ci, "rate")
        ET.SubElement(c_rate, "timebase").text = str(tb)
        ET.SubElement(c_rate, "ntsc").text = ntsc_str
        ET.SubElement(ci, "start").text = "0"
        ET.SubElement(ci, "end").text = str(total_frames)
        ET.SubElement(ci, "in").text = "0"
        ET.SubElement(ci, "out").text = str(total_frames)
        f_el = ET.SubElement(ci, "file", id=file_id)
        ET.SubElement(f_el, "name").text = filename
        ET.SubElement(f_el, "pathurl").text = f"file://localhost/{filename}"
        ET.SubElement(f_el, "duration").text = str(total_frames)
        if include_markers:
            for beat in manifest.depth_hero_beats or []:
                b0 = seconds_to_frame_count(beat.start_sec, fps_frac)
                b1 = max(b0 + 1, seconds_to_frame_count(beat.end_sec, fps_frac))
                mk = ET.SubElement(ci, "marker")
                ET.SubElement(mk, "name").text = beat.text
                ET.SubElement(mk, "comment").text = f"Depth Hero ({beat.emphasis})"
                ET.SubElement(mk, "in").text = str(b0)
                ET.SubElement(mk, "out").text = str(b1)

    _add_video_track("file_clean", clean_mp4_name, include_markers=True)
    if luma_matte_mp4_name:
        _add_video_track("file_matte", luma_matte_mp4_name, include_markers=False)

    audio = ET.SubElement(media, "audio")
    atr = ET.SubElement(audio, "track")
    aci = ET.SubElement(atr, "clipitem", id="ci_audio_clean")
    ET.SubElement(aci, "name").text = clean_mp4_name
    ET.SubElement(aci, "duration").text = str(total_frames)
    ET.SubElement(aci, "start").text = "0"
    ET.SubElement(aci, "end").text = str(total_frames)
    ET.SubElement(aci, "in").text = "0"
    ET.SubElement(aci, "out").text = str(total_frames)
    ET.SubElement(aci, "file", id="file_clean")

    return _pretty_xml(root)


def build_fcpxml(
    *,
    manifest: ClipManifest,
    slug: str,
    duration_sec: float,
    fps: float,
    clean_mp4_name: str,
    luma_matte_mp4_name: str | None = None,
    width: int = 1080,
    height: int = 1920,
) -> str:
    """Generate Apple Final Cut Pro / DaVinci Resolve FCPXML v1.11 using exact rational fractions."""
    fps_frac = fps_to_fraction(fps)
    total_frames = max(1, seconds_to_frame_count(duration_sec, fps_frac))
    frame_dur_str = _fcpxml_frame_duration(fps_frac)
    total_dur_str = _fcpxml_rational_time(total_frames, fps_frac)

    root = ET.Element("fcpxml", version="1.11")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{width}x{height}p",
        frameDuration=frame_dur_str,
        width=str(width),
        height=str(height),
        colorSpace="1-1-1 (Rec. 709)",
    )
    a_clean = ET.SubElement(
        resources,
        "asset",
        id="r2",
        name=clean_mp4_name,
        start="0s",
        duration=total_dur_str,
        hasVideo="1",
        hasAudio="1",
        format="r1",
        audioSources="1",
        audioChannels="2",
        audioRate="48000",
    )
    ET.SubElement(a_clean, "media-rep", kind="original-media", src=f"./{clean_mp4_name}")

    if luma_matte_mp4_name:
        a_matte = ET.SubElement(
            resources,
            "asset",
            id="r3",
            name=luma_matte_mp4_name,
            start="0s",
            duration=total_dur_str,
            hasVideo="1",
            hasAudio="0",
            format="r1",
        )
        ET.SubElement(a_matte, "media-rep", kind="original-media", src=f"./{luma_matte_mp4_name}")

    lib = ET.SubElement(root, "library")
    ev = ET.SubElement(lib, "event", name="Clipu NLE Export")
    proj = ET.SubElement(ev, "project", name=f"Clipu_{slug}")
    seq = ET.SubElement(
        proj,
        "sequence",
        format="r1",
        duration=total_dur_str,
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(seq, "spine")
    main_clip = ET.SubElement(
        spine,
        "asset-clip",
        ref="r2",
        offset="0s",
        name=clean_mp4_name,
        duration=total_dur_str,
        tcFormat="NDF",
    )
    if luma_matte_mp4_name:
        ET.SubElement(
            main_clip,
            "asset-clip",
            ref="r3",
            lane="1",
            offset="0s",
            name=luma_matte_mp4_name,
            duration=total_dur_str,
        )
    for beat in manifest.depth_hero_beats or []:
        b0 = seconds_to_frame_count(beat.start_sec, fps_frac)
        b1 = max(b0 + 1, seconds_to_frame_count(beat.end_sec, fps_frac))
        ET.SubElement(
            main_clip,
            "marker",
            start=_fcpxml_rational_time(b0, fps_frac),
            duration=_fcpxml_rational_time(b1 - b0, fps_frac),
            value=f"Depth Hero: {beat.text}",
        )

    return _pretty_xml(root)


def write_nle_timeline_files(
    *,
    manifest: ClipManifest,
    clip_dir: Path,
    slug: str,
    duration_sec: float,
    fps: float,
    clean_mp4_name: str,
    luma_matte_mp4_name: str | None = None,
) -> tuple[Path, Path, Path]:
    """Write {slug}.otio, {slug}_premiere.xml, and {slug}.fcpxml to clip_dir."""
    clip_dir.mkdir(parents=True, exist_ok=True)
    otio_path = clip_dir / f"{slug}.otio"
    premiere_path = clip_dir / f"{slug}_premiere.xml"
    fcpxml_path = clip_dir / f"{slug}.fcpxml"

    w = manifest.output_video.width or 1080
    h = manifest.output_video.height or 1920

    otio_path.write_text(
        build_otio_timeline_json(
            manifest=manifest,
            slug=slug,
            duration_sec=duration_sec,
            fps=fps,
            clean_mp4_name=clean_mp4_name,
            luma_matte_mp4_name=luma_matte_mp4_name,
            width=w,
            height=h,
        ),
        encoding="utf-8",
    )
    premiere_path.write_text(
        build_premiere_xmeml(
            manifest=manifest,
            slug=slug,
            duration_sec=duration_sec,
            fps=fps,
            clean_mp4_name=clean_mp4_name,
            luma_matte_mp4_name=luma_matte_mp4_name,
            width=w,
            height=h,
        ),
        encoding="utf-8",
    )
    fcpxml_path.write_text(
        build_fcpxml(
            manifest=manifest,
            slug=slug,
            duration_sec=duration_sec,
            fps=fps,
            clean_mp4_name=clean_mp4_name,
            luma_matte_mp4_name=luma_matte_mp4_name,
            width=w,
            height=h,
        ),
        encoding="utf-8",
    )
    return otio_path, premiere_path, fcpxml_path
