"""Agent 2: Hook Architect + Teaser Integrity Guard + Pre-Vision Teaser Timeline Assembler."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import httpx

from backend.config import Settings, get_settings
from worker.content_policy import ContentPolicy, build_agent_capability_brief, get_content_policy
from worker.edl_schema import BriefConstraints, HookPlan, TimeRange
from worker.highlights import _extract_json_payload
from worker.ingest import probe_media
from worker.look_presets import LookPresetConfig, resolve_look_preset
from worker.transcribe import TranscriptWord

logger = logging.getLogger(__name__)


def _clamp_hook_bar_text(raw: str, fallback: str = "Wait for the twist") -> str:
    clean = re.sub(r"\s+", " ", (raw or "").strip()).strip("\"'")
    if not clean:
        clean = fallback
    words = clean.split()[:6]
    out = " ".join(words)
    if len(out) > 42:
        clipped: list[str] = []
        for w in words:
            cand = " ".join([*clipped, w])
            if len(cand) <= 42:
                clipped.append(w)
            else:
                break
        out = " ".join(clipped) if clipped else out[:42].strip()
    return out


def _snap_range_to_words(
    words: Sequence[TranscriptWord],
    target_start: float,
    target_end: float,
    clip_duration: float,
) -> tuple[float, float] | None:
    if not words:
        return None
    start_w = min(words, key=lambda w: abs(w.start - target_start))
    # Pick an end word giving 1.5s..2.5s span
    candidates = [
        w
        for w in words
        if w.end > start_w.start + 1.45 and w.end <= min(clip_duration, start_w.start + 2.55)
    ]
    if not candidates:
        return None
    end_w = min(candidates, key=lambda w: abs(w.end - target_end))
    s = round(max(0.0, float(start_w.start)), 3)
    e = round(min(clip_duration, float(end_w.end)), 3)
    if 1.5 <= (e - s) <= 2.5:
        return s, e
    return None


def enforce_teaser_integrity_guard(
    plan: HookPlan,
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    enable_hook_swap: bool,
    brief_constraints: BriefConstraints | None,
    look: LookPresetConfig,
    content_policy: ContentPolicy | None = None,
) -> HookPlan:
    """Pure-Python Teaser Integrity Guard: strictly validates teaser_hook_swap & HookBar policy rules."""
    bar_txt = _clamp_hook_bar_text(plan.hook_bar_text)
    if content_policy is not None and content_policy.hook_bar_policy == "off":
        bar_txt = ""
    clamped_bar = bar_txt
    if plan.hook_mode != "teaser_hook_swap":
        return HookPlan(
            hook_mode=plan.hook_mode,
            teaser_source_range=None,
            teaser_transition=plan.teaser_transition,
            hook_bar_text=clamped_bar,
            frame_zero_ts=max(0.0, min(max(0.0, clip_duration - 0.2), float(plan.frame_zero_ts or 0.0))),
            hook_rationale=plan.hook_rationale,
        )

    forbid_reorder = bool(brief_constraints and brief_constraints.forbid_reordering)
    policy_forbids_swap = bool(content_policy is not None and not content_policy.allow_teaser_swap)
    if (
        not enable_hook_swap
        or forbid_reorder
        or policy_forbids_swap
        or not look.allows_cutaways
        or clip_duration < 18.0
        or plan.teaser_source_range is None
    ):
        return HookPlan(
            hook_mode="straight_cold_open",
            teaser_source_range=None,
            teaser_transition="hard_cut",
            hook_bar_text=clamped_bar,
            frame_zero_ts=max(0.0, float(plan.frame_zero_ts or 0.0)),
            hook_rationale="Teaser guard fallback: straight_cold_open",
        )

    ts0 = float(plan.teaser_source_range.start)
    ts1 = float(plan.teaser_source_range.end)
    if ts0 < 8.0 or ts1 > clip_duration - 0.3:
        return HookPlan(
            hook_mode="straight_cold_open",
            teaser_source_range=None,
            teaser_transition="hard_cut",
            hook_bar_text=clamped_bar,
            frame_zero_ts=0.0,
            hook_rationale="Teaser guard rejected range < 8.0s or past end",
        )

    snapped = _snap_range_to_words(words, ts0, ts1, clip_duration)
    if snapped is None:
        if 1.5 <= (ts1 - ts0) <= 2.5 and not words:
            snapped = (round(ts0, 3), round(ts1, 3))
        else:
            return HookPlan(
                hook_mode="straight_cold_open",
                teaser_source_range=None,
                teaser_transition="hard_cut",
                hook_bar_text=clamped_bar,
                frame_zero_ts=0.0,
                hook_rationale="Teaser guard rejected non-word-aligned or out-of-range duration",
            )

    return HookPlan(
        hook_mode="teaser_hook_swap",
        teaser_source_range=TimeRange(
            start=snapped[0],
            end=snapped[1],
            reason=plan.teaser_source_range.reason or "peak_curiosity_moment",
        ),
        teaser_transition=plan.teaser_transition,
        hook_bar_text=clamped_bar,
        frame_zero_ts=snapped[0],
        hook_rationale=plan.hook_rationale or "Word-aligned curiosity teaser swap",
    )


def _build_deterministic_hook_plan(
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    on_screen_hook: str,
    climax_ts: float | None,
    enable_hook_swap: bool,
    brief_constraints: BriefConstraints | None,
    look: LookPresetConfig,
    content_policy: ContentPolicy | None = None,
) -> HookPlan:
    bar_txt = "" if (content_policy and content_policy.hook_bar_policy == "off") else _clamp_hook_bar_text(
        on_screen_hook or "Watch what happens next"
    )
    first_w_start = float(words[0].start) if words else 0.0
    frame_zero = round(max(0.0, first_w_start - 0.12), 3) if first_w_start > 0.25 else 0.0

    forbid_reorder = bool(brief_constraints and brief_constraints.forbid_reordering)
    policy_allows_swap = True if content_policy is None else bool(content_policy.allow_teaser_swap)
    can_swap = (
        enable_hook_swap
        and not forbid_reorder
        and policy_allows_swap
        and look.allows_cutaways
        and clip_duration >= 18.0
        and len(words) >= 12
    )
    if can_swap:
        anchor = climax_ts if (climax_ts is not None and 8.5 <= climax_ts <= clip_duration - 2.0) else clip_duration * 0.65
        anchor = max(8.2, min(clip_duration - 2.5, anchor))
        snapped = _snap_range_to_words(words, anchor, anchor + 2.0, clip_duration)
        if snapped is not None and snapped[0] >= 8.0:
            return HookPlan(
                hook_mode="teaser_hook_swap",
                teaser_source_range=TimeRange(start=snapped[0], end=snapped[1], reason="deterministic_climax_teaser"),
                teaser_transition="flash_whoosh",
                hook_bar_text=bar_txt,
                frame_zero_ts=snapped[0],
                hook_rationale="Selected peak moment >=8s as 2s cold-open teaser",
            )

    opening_txt = " ".join(w.word for w in words[:8]).lower()
    is_q = "?" in opening_txt or any(opening_txt.startswith(q) for q in ("why ", "how ", "what ", "did ", "kya "))
    return HookPlan(
        hook_mode="question_lead" if is_q else "straight_cold_open",
        teaser_source_range=None,
        teaser_transition="hard_cut",
        hook_bar_text=bar_txt,
        frame_zero_ts=frame_zero,
        hook_rationale="Deterministic clean opening on first spoken phrase",
    )


async def plan_hook(
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    on_screen_hook: str = "",
    climax_ts: float | None = None,
    genre: str = "podcast",
    look_preset: str | LookPresetConfig = "classic",
    enable_hook_swap: bool = True,
    brief_constraints: BriefConstraints | None = None,
    content_policy: ContentPolicy | None = None,
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> HookPlan:
    """Agent 2 (Hook Architect): plan opening hook & optional word-aligned 1.5-2.5s teaser swap."""
    settings = settings or get_settings()
    look = look_preset if isinstance(look_preset, LookPresetConfig) else resolve_look_preset(look_preset)
    policy = content_policy or get_content_policy(genre)
    fallback = _build_deterministic_hook_plan(
        words=words,
        clip_duration=clip_duration,
        on_screen_hook=on_screen_hook,
        climax_ts=climax_ts,
        enable_hook_swap=enable_hook_swap,
        brief_constraints=brief_constraints,
        look=look,
        content_policy=policy,
    )

    if not words or (not (settings.openrouter_api_key or "").strip() and llm_transport is None):
        return enforce_teaser_integrity_guard(
            fallback,
            words=words,
            clip_duration=clip_duration,
            enable_hook_swap=enable_hook_swap,
            brief_constraints=brief_constraints,
            look=look,
            content_policy=policy,
        )

    model = settings.openrouter_llm_model or settings.openrouter_highlight_model
    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}",
        "Content-Type": "application/json",
    }
    digest = " ".join(f"[{w.start:.2f}]{w.word}" for w in words[:180])[:3500]
    can_suggest_swap = (
        enable_hook_swap
        and not (brief_constraints and brief_constraints.forbid_reordering)
        and bool(policy.allow_teaser_swap)
        and look.allows_cutaways
        and clip_duration >= 18.0
    )
    cap_brief = build_agent_capability_brief(policy, look, agent_role="hook")
    bar_rule = (
        'HookBar policy is OFF for this cinema/music clip: return hook_bar_text="".\n'
        if policy.hook_bar_policy == "off"
        else "Write a curiosity-gap hook_bar_text (<=6 words, <=42 chars, NEVER spoil the punchline).\n"
    )
    prompt = (
        f"{cap_brief}\n"
        f"Look: {look.preset_id} | Duration: {clip_duration:.2f}s | Climax: {climax_ts or 0.0:.2f}s\n"
        f"Suggested hook: {on_screen_hook!r}\n"
        f"Teaser swap allowed: {can_suggest_swap} (if true, teaser_source_range must be 1.5s-2.5s starting >= 8.0s).\n"
        f"{bar_rule}"
        'Respond strictly as JSON: {"hook_mode": "straight_cold_open|teaser_hook_swap|question_lead", '
        '"teaser_source_range": {"start": float, "end": float, "reason": str} | null, '
        '"teaser_transition": "flash_whoosh|hard_cut", "hook_bar_text": str, '
        '"frame_zero_ts": float, "hook_rationale": str}\n\n'
        f"WORDS:\n{digest}"
    )

    try:
        client_kwargs: dict[str, Any] = {}
        if llm_transport is not None:
            client_kwargs["transport"] = llm_transport
        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.post(
                url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "You are an elite viral short-form Hook Architect. Output strict JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 350,
                    "response_format": {"type": "json_object"},
                    "reasoning": {"effort": "none"},
                },
                timeout=12.0,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage")
            if cost_accumulator is not None and isinstance(usage, dict) and usage.get("cost") is not None:
                cost_accumulator.append(float(usage["cost"]))
            raw = _extract_json_payload(data["choices"][0]["message"]["content"])
            parsed = HookPlan.model_validate(raw)
            return enforce_teaser_integrity_guard(
                parsed,
                words=words,
                clip_duration=clip_duration,
                enable_hook_swap=enable_hook_swap,
                brief_constraints=brief_constraints,
                look=look,
                content_policy=policy,
            )
    except Exception as exc:
        logger.warning("Hook Architect LLM failed (%s); using deterministic fallback", exc)
        return enforce_teaser_integrity_guard(
            fallback,
            words=words,
            clip_duration=clip_duration,
            enable_hook_swap=enable_hook_swap,
            brief_constraints=brief_constraints,
            look=look,
            content_policy=policy,
        )


@dataclass
class TeaserAssemblyResult:
    assembled_clip_path: Path
    words: list[TranscriptWord]
    teaser_word_indices: set[int]
    protected_pauses: list[TimeRange]
    climax_ts: float | None
    teaser_seam_sec: float | None
    duration_sec: float


def _remap_timestamp_with_teaser(t: float, segments: Sequence[tuple[float, float]]) -> float:
    acc = 0.0
    for s0, e0 in segments:
        if s0 <= t <= e0:
            return round(acc + (t - s0), 3)
        acc += max(0.0, e0 - s0)
    return round(min(acc, max(0.0, t)), 3)


def assemble_teaser_timeline(
    *,
    source_clip_path: Path,
    output_assembled_path: Path,
    hook_plan: HookPlan,
    words: Sequence[TranscriptWord],
    protected_pauses: Sequence[TimeRange] = (),
    climax_ts: float | None = None,
    target_fps: int = 30,
) -> TeaserAssemblyResult:
    """Assemble linear CFR `assembled_clip.mp4` strictly keeping `source_clip.mp4` 100% immutable.

    Runs AFTER VAD/atempo and BEFORE pyloudnorm + Branch B Vision/Tracking/Matting.
    """
    output_assembled_path.parent.mkdir(parents=True, exist_ok=True)
    if source_clip_path.resolve() == output_assembled_path.resolve():
        raise ValueError("assembled_clip_path must be distinct from immutable source_clip_path")

    meta = probe_media(source_clip_path)
    dur = max(0.5, float(meta.duration))
    fps_val = max(24, int(round(target_fps or meta.fps or 30)))

    if hook_plan.hook_mode != "teaser_hook_swap" or hook_plan.teaser_source_range is None:
        shutil.copy2(source_clip_path, output_assembled_path)
        return TeaserAssemblyResult(
            assembled_clip_path=output_assembled_path,
            words=list(words),
            teaser_word_indices=set(),
            protected_pauses=list(protected_pauses),
            climax_ts=climax_ts,
            teaser_seam_sec=None,
            duration_sec=round(dur, 3),
        )

    t0 = max(0.0, min(dur - 0.5, float(hook_plan.teaser_source_range.start)))
    t1 = max(t0 + 0.5, min(dur, float(hook_plan.teaser_source_range.end)))
    teaser_dur = round(t1 - t0, 3)

    # Timeline order: [teaser: t0..t1] + [body_part1: 0..t0] + ([body_part2: t1..dur] if dur - t1 > 0.15)
    # Wait: teaser keeps peak at front WITHOUT removing context from body OR carving out so no footage repeats?
    # Let's check existing manifest invariant: disjoint source segments or clean cold-open preview!
    # Wait: carving out [t0..t1] makes segments strictly disjoint, OR duplicating a 2s flash-forward teaser?
    # In `assemble_teaser_timeline`, carving out OR keeping [t0..t1] at front:
    # Let's look at the prompt: "writes one linear CFR assembled_clip.mp4, shifted word timestamps (is_teaser=True), and teaser_seam_sec."
    # Carving out [0..t0] and [t1..dur] after [t0..t1] ensures zero repeated words in captions and clean disjoint segments!
    # Wait - if t0 is near climax at 12s of a 20s clip, [t0..t1] then [0..t0] then [t1..dur] keeps every frame once and shifts all timestamps cleanly.
    segs: list[tuple[float, float]] = [(t0, t1)]
    if t0 > 0.15:
        segs.append((0.0, t0))
    if dur - t1 > 0.15:
        segs.append((t1, dur))

    fg_lines: list[str] = []
    n = len(segs)
    fg_lines.append(f"[0:v]split={n}" + "".join(f"[vs{i}]" for i in range(n)))
    if meta.has_audio:
        fg_lines.append(f"[0:a]asplit={n}" + "".join(f"[as{i}]" for i in range(n)))

    v_ins: list[str] = []
    a_ins: list[str] = []
    for i, (s0, e0) in enumerate(segs):
        fg_lines.append(f"[vs{i}]trim=start={s0:.3f}:end={e0:.3f},setpts=PTS-STARTPTS,fps={fps_val}[vc{i}]")
        v_ins.append(f"[vc{i}]")
        if meta.has_audio:
            seg_d = max(0.05, e0 - s0)
            fade_out = max(0.0, seg_d - 0.01)
            fade = f",afade=t=in:st=0:d=0.01,afade=t=out:st={fade_out:.3f}:d=0.01" if seg_d >= 0.08 else ""
            fg_lines.append(
                f"[as{i}]atrim=start={s0:.3f}:end={e0:.3f},asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0{fade}[ac{i}]"
            )
            a_ins.append(f"[ac{i}]")

    if meta.has_audio:
        paired = "".join(f"{v_ins[i]}{a_ins[i]}" for i in range(n))
        fg_lines.append(f"{paired}concat=n={n}:v=1:a=1[vout][aout]")
    else:
        fg_lines.append(f"{''.join(v_ins)}concat=n={n}:v=1:a=0[vout]")

    with tempfile.TemporaryDirectory(prefix="clipu_teaser_") as td:
        td_p = Path(td)
        fscript = td_p / "teaser_filter.txt"
        fscript.write_text(";\n".join(fg_lines), encoding="utf-8")
        tmp_out = td_p / "assembled.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_clip_path),
            "-filter_complex_script",
            str(fscript),
            "-map",
            "[vout]",
            "-r",
            str(fps_val),
            "-fps_mode",
            "cfr",
        ]
        if meta.has_audio:
            cmd.extend(["-map", "[aout]", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"])
        else:
            cmd.append("-an")
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not tmp_out.exists():
            raise RuntimeError(f"Teaser timeline assembly failed: {proc.stderr.strip()}")
        shutil.move(str(tmp_out), str(output_assembled_path))

    # Remap words in exact playback order: [teaser words] then [body words]
    remapped_words: list[TranscriptWord] = []
    teaser_indices: set[int] = set()
    acc_offset = 0.0
    for seg_idx, (s0, e0) in enumerate(segs):
        for w in words:
            w_mid = (float(w.start) + float(w.end)) / 2.0
            if s0 <= w_mid <= e0:
                ns = round(acc_offset + max(0.0, float(w.start) - s0), 3)
                ne = round(acc_offset + min(e0 - s0, max(0.05, float(w.end) - s0)), 3)
                if ne <= ns:
                    ne = round(ns + 0.05, 3)
                idx_out = len(remapped_words)
                if seg_idx == 0:
                    teaser_indices.add(idx_out)
                tw = TranscriptWord(
                    word=w.word,
                    start=ns,
                    end=ne,
                    confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
                )
                # Attach is_teaser flag cleanly for downstream caption/layout inspection
                try:
                    setattr(tw, "is_teaser", seg_idx == 0)
                except Exception:
                    pass
                remapped_words.append(tw)
        acc_offset += max(0.0, e0 - s0)

    remapped_pauses: list[TimeRange] = []
    for pp in protected_pauses or ():
        mid = (pp.start + pp.end) / 2.0
        for acc_base, (s0, e0) in _iter_segment_offsets(segs):
            if s0 <= mid <= e0:
                ns = round(acc_base + max(0.0, pp.start - s0), 3)
                ne = round(acc_base + min(e0 - s0, pp.end - s0), 3)
                if ne > ns + 0.1:
                    remapped_pauses.append(TimeRange(start=ns, end=ne, reason=pp.reason))
                break

    remapped_climax = _remap_timestamp_with_teaser(climax_ts, segs) if climax_ts is not None else None
    final_meta = probe_media(output_assembled_path)
    return TeaserAssemblyResult(
        assembled_clip_path=output_assembled_path,
        words=remapped_words,
        teaser_word_indices=teaser_indices,
        protected_pauses=remapped_pauses,
        climax_ts=remapped_climax,
        teaser_seam_sec=teaser_dur,
        duration_sec=round(float(final_meta.duration or acc_offset), 3),
    )


def _iter_segment_offsets(segs: Sequence[tuple[float, float]]) -> list[tuple[float, tuple[float, float]]]:
    out = []
    acc = 0.0
    for s0, e0 in segs:
        out.append((acc, (s0, e0)))
        acc += max(0.0, e0 - s0)
    return out
