"""Phase 3 Verification: OpenRouter mocks, cost tracking, dedup, box_2d, and FastAPI endpoints."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import create_app
from worker.highlights import HighlightCandidate, _deduplicate_candidates
from worker.layout_router import _median_box_2d
from worker.manifest import EDLSegment, ViralityAxes
from worker.pipeline import run_full_pipeline
from worker.transcribe import stitch_chunk_transcripts


def _make_short_mp4(path: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        timeout=60,
    )
    return path


def test_chunk_stitch_sliding_window_dedup_and_median_box():
    # Chunk stitching
    words, _ = stitch_chunk_transcripts(
        [
            (0.0, {"words": [{"word": "One", "start": 0.1, "end": 0.4}]}),
            (900.0, {"words": [{"word": "Two", "start": 0.2, "end": 0.5}]}),
        ]
    )
    assert words[1].start == pytest.approx(900.2, abs=0.01)

    # Sliding-window overlap dedup keeps higher virality score
    c1 = HighlightCandidate(
        clip_id="a",
        segments=[EDLSegment(source_start=10.0, source_end=40.0)],
        virality_score=92,
        virality_reason="Best",
        virality_axes=ViralityAxes(),
        hook_title="Best",
        social_caption="",
        source_start=10.0,
        source_end=40.0,
    )
    c2 = HighlightCandidate(
        clip_id="b",
        segments=[EDLSegment(source_start=12.0, source_end=42.0)],
        virality_score=74,
        virality_reason="Overlap",
        virality_axes=ViralityAxes(),
        hook_title="Overlap",
        social_caption="",
        source_start=12.0,
        source_end=42.0,
    )
    deduped = _deduplicate_candidates([c2, c1])
    assert len(deduped) == 1
    assert deduped[0].clip_id == "a"

    # Median box_2d jitter stabilization ([x_min, y_min, x_max, y_max])
    med = _median_box_2d([[100, 100, 400, 400], [105, 102, 405, 398], [800, 800, 990, 990]])
    assert med == [105, 102, 405, 400]


@pytest.mark.asyncio
async def test_openrouter_cost_tracking_and_fastapi_endpoints(tmp_path, monkeypatch, auth_headers_factory):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'api_test.db').as_posix()}")
    monkeypatch.setenv("ASSETS_FONTS_DIR", str(Path("./assets/fonts").resolve()))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("COMPUTE_MODE", "local_amd")
    headers = auth_headers_factory()
    settings = get_settings()

    src_video = _make_short_mp4(tmp_path / "input.mp4")

    async def stt_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "words": [
                    {"word": "Clip", "start": 0.1, "end": 0.5},
                    {"word": "Forge", "start": 0.5, "end": 1.0},
                    {"word": "rocks!", "start": 1.0, "end": 1.6},
                ],
                "usage": {"cost": 0.0012},
            },
        )

    async def llm_handler(_req: httpx.Request) -> httpx.Response:
        payload = {
            "candidates": [
                {
                    "source_start": 0.0,
                    "source_end": 3.8,
                    "segments": [{"source_start": 0.0, "source_end": 3.8, "role": "body"}],
                    "hook_title": "ClipForge Rocks",
                    "social_caption": "Demo",
                    "virality_reason": "Sharp test",
                    "axes": {
                        "hook_strength": 90,
                        "standalone_coherence": 85,
                        "emotional_escalation": 80,
                        "information_density_or_payoff": 88,
                        "acoustic_energy": 82,
                    },
                }
            ]
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"cost": 0.0025},
            },
        )

    async def vlm_handler(_req: httpx.Request) -> httpx.Response:
        payload = {"shots": [{"shot_id": "s1", "layout": "TRACK", "two_speakers_simultaneous_ratio": 0.0}]}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"cost": 0.0008},
            },
        )

    _meta, _tr, outputs, total_cost = await run_full_pipeline(
        job_id="job_or_mock",
        source_type="upload",
        source_value=str(src_video),
        target_clips=1,
        settings=settings,
        stt_transport=httpx.MockTransport(stt_handler),
        llm_transport=httpx.MockTransport(llm_handler),
        vlm_transport=httpx.MockTransport(vlm_handler),
    )
    assert total_cost == pytest.approx(0.0045, abs=1e-6)
    out = outputs[0]

    await init_db()
    factory = get_session_factory()
    async with factory() as session:
        session.add(
            JobRecord(
                id="job_or_mock",
                source_type="upload",
                source_value=str(src_video),
                status="completed",
                stage="completed",
                progress=100,
                message="Done",
                target_clips=1,
                openrouter_cost_usd=total_cost,
            )
        )
        session.add(
            ClipRecord(
                job_id="job_or_mock",
                clip_id=out.clip_id,
                virality_score=out.manifest.virality_score,
                virality_reason=out.manifest.virality_reason,
                hook_title=out.manifest.hook_title,
                social_caption=out.manifest.social_caption,
                manifest_path=str(out.manifest_path),
                source_clip_path=str(out.source_clip_path),
                rendered_path=str(out.rendered_path),
                render_version=1,
            )
        )
        await session.commit()

    app = create_app()
    with TestClient(app) as client:
        # GET /api/jobs/{id}
        job_res = client.get("/api/jobs/job_or_mock", headers=headers)
        assert job_res.status_code == 200
        assert job_res.json()["openrouter_cost_usd"] == pytest.approx(0.0045, abs=1e-6)

        # PATCH /api/clips/{clip_id}/manifest
        edited = out.manifest.model_copy(deep=True)
        edited.captions.preset = "clean_minimal"
        patch_res = client.patch(
            f"/api/clips/{out.clip_id}/manifest",
            json={"manifest": edited.model_dump(), "rerender": True},
            headers=headers,
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["render_version"] == 2

        # POST /api/clips/{clip_id}/rerender
        rerender_res = client.post(
            f"/api/clips/{out.clip_id}/rerender?job_id=job_or_mock",
            headers=headers,
        )
        assert rerender_res.status_code == 200
        assert rerender_res.json()["render_version"] == 3

        # HTTP Range request on rendered MP4
        range_res = client.get(
            f"/api/jobs/job_or_mock/clips/{out.clip_id}/video",
            headers={**headers, "Range": "bytes=0-1023"},
        )
        assert range_res.status_code == 206
        assert len(range_res.content) == 1024

        # POST /api/jobs (JSON URL create) with mocked pre-flight URL probe
        import backend.routes as routes_mod

        async def fake_inspect_url(_url: str, settings=None):
            return {"duration_sec": 90.0, "is_live": False, "title": "Mock Video"}

        monkeypatch.setattr(routes_mod, "inspect_youtube_url", fake_inspect_url)
        post_job = client.post(
            "/api/jobs",
            json={"url": "https://example.com/v.mp4", "target_clips": 2},
            headers=headers,
        )
        assert post_job.status_code == 200
        assert post_job.json()["status"] == "queued"

    await reset_db_globals()
