"""End-to-end synthetic-video smoke test covering all 7 stages + selective re-render."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db
from backend.main import create_app
from worker.ingest import probe_media
from worker.pipeline import rerender_clip, run_full_pipeline


def _generate_synthetic_video(path: Path) -> Path:
    """Create a 6-second 1280x720 30fps 2-shot synthetic MP4 with sine audio via FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=30:duration=3",
        "-f",
        "lavfi",
        "-i",
        "smptebars=size=1280x720:rate=30:duration=3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=6",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)
    return path


@pytest.mark.asyncio
async def test_e2e_synthetic_pipeline_and_selective_rerender(tmp_path, monkeypatch, auth_headers_factory):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("ASSETS_FONTS_DIR", str(Path("./assets/fonts").resolve()))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("COMPUTE_MODE", "local_amd")
    headers = auth_headers_factory()

    from backend.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()

    src_video = _generate_synthetic_video(tmp_path / "synthetic_input.mp4")

    async def stt_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "words": [
                    {"word": "Here", "start": 0.2, "end": 0.6},
                    {"word": "is", "start": 0.6, "end": 0.9},
                    {"word": "why", "start": 0.9, "end": 1.3},
                    {"word": "90%", "start": 1.4, "end": 2.0},
                    {"word": "win.", "start": 2.1, "end": 2.8},
                ],
                "segments": [{"text": "Here is why 90% win.", "start": 0.2, "end": 2.8}],
            },
        )

    async def llm_handler(_req: httpx.Request) -> httpx.Response:
        payload = {
            "candidates": [
                {
                    "source_start": 0.0,
                    "source_end": 5.8,
                    "segments": [{"source_start": 0.0, "source_end": 5.8, "role": "body"}],
                    "hook_title": "Why 90% Win",
                    "social_caption": "Synthetic smoke clip",
                    "virality_reason": "Clear test hook",
                    "axes": {
                        "hook_strength": 92,
                        "standalone_coherence": 88,
                        "emotional_escalation": 85,
                        "information_density_or_payoff": 89,
                        "acoustic_energy": 80,
                    },
                }
            ]
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    async def vlm_handler(_req: httpx.Request) -> httpx.Response:
        payload = {
            "shots": [
                {"shot_id": "s1", "layout": "TRACK", "two_speakers_simultaneous_ratio": 0.0},
                {
                    "shot_id": "s2",
                    "layout": "WIDE_BLUR",
                    "two_speakers_simultaneous_ratio": 0.0,
                    "frame_boxes": [[100, 100, 900, 900]],
                },
            ]
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    meta, transcript, outputs, _cost = await run_full_pipeline(
        job_id="job_smoke",
        source_type="upload",
        source_value=str(src_video),
        target_clips=1,
        settings=settings,
        stt_transport=httpx.MockTransport(stt_handler),
        llm_transport=httpx.MockTransport(llm_handler),
        vlm_transport=httpx.MockTransport(vlm_handler),
    )

    assert meta.width == 1280 and meta.height == 720
    assert len(transcript.words) == 5
    assert len(outputs) == 1

    out = outputs[0]
    assert out.manifest_path.exists()
    assert out.source_clip_path.exists()
    assert out.rendered_path.exists()
    assert (out.rendered_path.parent / "clip.ass").exists()

    rendered_meta = probe_media(out.rendered_path)
    assert rendered_meta.width == 1080
    assert rendered_meta.height == 1920
    assert rendered_meta.has_audio

    # Verify selective re-render with edited layout & preset
    edited = out.manifest.model_copy(deep=True)
    edited.captions.preset = "neon_pop"
    edited.hook_title_enabled = True
    edited.shots[0].layout = "SPLIT"
    edited.shots[0].caption_y = 960
    edited.shots[0].panes = {
        "top": edited.shots[0].panes["main"].model_copy(update={"crop_box": [0, 0, 640, 720]}),
        "bottom": edited.shots[0].panes["main"].model_copy(update={"crop_box": [640, 0, 1280, 720]}),
    }

    re_path = rerender_clip("job_smoke", out.clip_id, edited, settings=settings)
    assert re_path.exists()
    re_meta = probe_media(re_path)
    assert re_meta.width == 1080 and re_meta.height == 1920

    # Verify FastAPI manifest PUT + video streaming endpoint
    await init_db()
    factory = get_session_factory()
    async with factory() as session:
        session.add(
            JobRecord(
                id="job_smoke",
                source_type="upload",
                source_value=str(src_video),
                status="completed",
                stage="completed",
                progress=100,
                message="Done",
                target_clips=1,
            )
        )
        session.add(
            ClipRecord(
                job_id="job_smoke",
                clip_id=out.clip_id,
                virality_score=edited.virality_score,
                virality_reason=edited.virality_reason,
                hook_title=edited.hook_title,
                social_caption=edited.social_caption,
                manifest_path=str(out.manifest_path),
                source_clip_path=str(out.source_clip_path),
                rendered_path=str(out.rendered_path),
                render_version=1,
            )
        )
        await session.commit()

    app = create_app()
    with TestClient(app) as client:
        resp = client.put(
            f"/api/jobs/job_smoke/clips/{out.clip_id}/manifest",
            json={"manifest": edited.model_dump(), "rerender": True},
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["render_version"] == 2

        vid_resp = client.get(f"/api/jobs/job_smoke/clips/{out.clip_id}/video", headers=headers)
        assert vid_resp.status_code == 200
        assert len(vid_resp.content) > 1000
