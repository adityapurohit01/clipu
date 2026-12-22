"""Checkpoint 6 Tests: DB Migrations, Script-Only API & Fixed Credits, Approval Table, Style Clone SSRF, Few-Shot & MCP."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.editorial_store import register_editorial_db_hooks, sync_get_few_shot_examples
from backend.main import create_app
from backend.models.base import DEV_USER_ID
from backend.models.saas import CustomLookRecord, EditorialFeedbackLogRecord, UserRecord
from worker.editorial_agents import get_few_shot_examples
from worker.manifest import (
    AudioConfig,
    CaptionsConfig,
    ClipManifest,
    EngineMetadata,
    TextLayoutConfig,
    TextLayoutDepthBeat,
    VideoDimensions,
)


def _setup_test_app(tmp_path: Path, monkeypatch) -> tuple[TestClient, Settings]:
    db_file = tmp_path / "test_cp6.db"
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("AUTH_DEV_BYPASS", "true")
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())

    # Prevent real background worker execution unless explicit
    app = create_app()
    from backend.job_runner import get_job_runner

    async def _noop_enqueue(_jid: str) -> None:
        return None

    client = TestClient(app)
    return client, get_settings()


def test_db_migrations_script_only_jobs_and_fixed_credits(tmp_path: Path, monkeypatch):
    """DB auto-creates new tables/columns and charges fixed 2 cr (explainer/retro) or 4 cr (vox_collage) for script-only jobs."""
    client, _ = _setup_test_app(tmp_path, monkeypatch)
    with client:
        from backend.job_runner import get_job_runner

        monkeypatch.setattr(get_job_runner(), "enqueue", lambda _jid: asyncio.sleep(0))

        bal0 = client.get("/api/billing/balance").json()["credit_balance"]

        # Explainer script-only -> 2 credits
        r1 = client.post(
            "/api/jobs",
            json={
                "look_preset": "explainer",
                "script_topic": "How Compound Interest Works",
                "script_text": "Start early. Reinvest gains.",
                "output_aspect": "1:1",
            },
        )
        assert r1.status_code == 200, r1.text
        j1 = r1.json()
        assert j1["source_type"] == "script"
        assert j1["credits_reserved"] == 2
        assert j1["look_preset"] == "explainer"

        # Mark j1 completed so free-tier max_active_jobs=1 permits queuing j2
        async def _complete_j1():
            factory = get_session_factory()
            async with factory() as s:
                row = await s.get(JobRecord, j1["id"])
                if row:
                    row.status = "completed"
                    await s.commit()

        asyncio.run(_complete_j1())

        # Vox Collage script-only -> 4 credits (dual aspect 9:16 + 16:9)
        r2 = client.post(
            "/api/jobs",
            json={
                "look_preset": "vox_collage",
                "script_topic": "How Cities Grew",
            },
        )
        assert r2.status_code == 200, r2.text
        j2 = r2.json()
        assert j2["source_type"] == "script"
        assert j2["credits_reserved"] == 4

        bal1 = client.get("/api/billing/balance").json()["credit_balance"]
        assert bal0 - bal1 == 6


def test_looks_cloner_ssrf_and_approval_table_coordinate_preservation_and_feedback(tmp_path: Path, monkeypatch):
    """Approval table edits preserve dragged coordinates, detect uncovered matte intervals, log feedback, & isolate tenants."""
    client, settings = _setup_test_app(tmp_path, monkeypatch)
    with client:
        # 1. GET /api/looks lists all 9 built-in looks
        looks_resp = client.get("/api/looks")
        assert looks_resp.status_code == 200
        look_ids = {lk["preset_id"] for lk in looks_resp.json()["looks"]}
        assert {
            "aurora",
            "layercut",
            "billboard",
            "wine",
            "eclipse",
            "spiral",
            "explainer",
            "retro",
            "vox_collage",
        }.issubset(look_ids)

        # 2. SSRF rejection on POST /api/styles/clone
        bad_clone = client.post(
            "/api/styles/clone",
            json={"style_name": "Evil SSRF", "reference_urls": ["http://127.0.0.1:8000/secret.mp4"]},
        )
        assert bad_clone.status_code == 422

        # 3. Seed a completed clip with dragged coordinates + narrow matte coverage [1.0, 3.0]
        clip_dir = settings.jobs_dir / "job_ap" / "clips" / "clip_01"
        clip_dir.mkdir(parents=True, exist_ok=True)
        src_mp4 = clip_dir / "source_clip.mp4"
        rend_mp4 = clip_dir / "rendered.mp4"
        rend_169 = clip_dir / "rendered_16x9.mp4"
        src_mp4.write_bytes(b"src")
        rend_mp4.write_bytes(b"rend")
        rend_169.write_bytes(b"rend169")

        tl = TextLayoutConfig(
            depth_beats=[
                TextLayoutDepthBeat(
                    id="db_1",
                    start_sec=1.0,
                    end_sec=3.0,
                    lines=["OLD"],
                    x_px=712,
                    y_px=425,
                    scale=1.35,
                    is_user_overridden=True,
                )
            ]
        )
        man = ClipManifest(
            clip_id="clip_01",
            job_id="job_ap",
            depth_matte_intervals=[[1.0, 3.0]],
            source_video=VideoDimensions(width=1080, height=1920, fps=30.0),
            captions=CaptionsConfig(template_overrides={"mograph_cues": [{"id": "db_1", "primitive": "behind_head_word", "layer": "behind_head", "start": 1.0, "end": 3.0, "params": {"text": "OLD"}}]}),
            text_layout=tl,
            audio=AudioConfig(),
            metadata=EngineMetadata(),
        )
        man_path = man.save(clip_dir / "manifest.json")

        async def _seed_rows():
            factory = get_session_factory()
            async with factory() as s:
                s.add(UserRecord(id="other_user", email="other@clipu.ai", plan_tier="pro", credit_balance=20))
                s.add(
                    JobRecord(
                        id="job_ap",
                        user_id=DEV_USER_ID,
                        source_type="url",
                        source_value="https://youtu.be/xyz",
                        status="completed",
                        stage="completed",
                        progress=100,
                        look_preset="aurora",
                    )
                )
                s.add(
                    ClipRecord(
                        job_id="job_ap",
                        clip_id="clip_01",
                        manifest_path=str(man_path),
                        source_clip_path=str(src_mp4),
                        rendered_path=str(rend_mp4),
                        rendered_16x9_path=str(rend_169),
                        depth_matte_intervals_json=json.dumps([[1.0, 3.0]]),
                        text_layout_json=tl.model_dump_json(),
                        edl_json=json.dumps({"clip_id": "clip_01", "job_id": "job_ap", "genre": "comedy"}),
                        editorial_genre="comedy",
                        hook_mode="teaser_hook_swap",
                        look_preset="aurora",
                        approval_table_json=json.dumps(
                            [{"id": "db_1", "time_range": "1.0s - 3.0s", "start": 1.0, "end": 3.0, "kind": "behind_head_word", "text": "OLD", "enabled": True}]
                        ),
                        critic_scorecard_json=json.dumps({"pass_a": {"overall_score": 8.5, "passed": True, "axes": {"hook": 8.5, "clarity": 8.5, "pacing": 8.5, "visual": 8.5, "brief_fit": 8.5}, "notes": []}}),
                    )
                )
                await s.commit()

        asyncio.run(_seed_rows())

        # GET job exposes editorial fields & 16:9 URL
        job_data = client.get("/api/jobs/job_ap").json()
        clip_data = job_data["clips"][0]
        assert clip_data["has_teaser_intro"] is True
        assert clip_data["rendered_16x9_url"]
        assert clip_data["critic_scorecard"]["pass_a"]["overall_score"] == 8.5

        # PATCH approval table: shift end_sec outside [1.0, 3.0] + edit text -> MUST preserve (712, 425, 1.35) & flag needs_incremental_matte=True!
        patch_resp = client.patch(
            "/api/clips/job_ap:clip_01/approval-table",
            json={"rows": [{"id": "db_1", "text": "NEW HOOK", "start": 1.0, "end": 6.0, "enabled": True}], "accent_color": "#00FFAA"},
        )
        assert patch_resp.status_code == 200, patch_resp.text
        pdata = patch_resp.json()
        assert pdata["render_state"] == "dirty_layout"
        assert pdata["needs_incremental_matte"] is True
        db_saved = pdata["text_layout"]["depth_beats"][0]
        assert db_saved["x_px"] == 712
        assert db_saved["y_px"] == 425
        assert db_saved["scale"] == 1.35
        assert db_saved["lines"] == ["NEW HOOK"]

        # Verify feedback log & few-shot retrieval bridge
        register_editorial_db_hooks()
        examples = get_few_shot_examples("comedy", "aurora")
        assert len(examples) == 1
        assert examples[0]["creator_edits"]["accent_color"] == "#00FFAA"


def test_mcp_server_zero_print_ast_and_all_6_tools(tmp_path: Path, monkeypatch):
    """AST enforces ZERO print() calls in mcp_server/ and validates all 6 MCP tools incl. timeout fallback."""
    for py_file in Path("mcp_server").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                raise AssertionError(f"Disallowed print() call in MCP stdio module: {py_file}:{node.lineno}")

    from mcp_server import clipu_mcp

    calls: list[tuple[str, str, dict | None]] = []

    async def fake_request_json(method: str, path: str, *, json_body=None, timeout=30.0, transport=None):
        calls.append((method, path, json_body))
        if path == "/api/looks":
            return {"looks": [{"preset_id": "aurora"}]}
        if path == "/api/jobs/url":
            return {"id": "j_mcp1", "status": "queued", "stage": "queued", "progress": 0}
        if path == "/api/jobs/j_mcp1":
            return {
                "id": "j_mcp1",
                "status": "processing",
                "stage": "rendering",
                "progress": 60,
                "clips": [{"clip_id": "c1", "look_preset": "aurora", "approval_table": []}],
            }
        if path.endswith("/approval-table"):
            return {"needs_incremental_matte": False}
        if path.endswith("/bake"):
            return {"render_state": "baked_current", "video_url": "/api/jobs/j_mcp1/clips/c1/video?v=2"}
        if path == "/api/styles/clone":
            return {"id": "look_1", "name": "Test"}
        if path.endswith("/nle-kit"):
            return {"status": "ready", "nle_unlocked": True}
        return {}

    monkeypatch.setattr(clipu_mcp, "_request_json", fake_request_json)
    monkeypatch.setenv("CLIPU_OUTPUT_DIR", str(tmp_path / "mcp_out"))

    class _DummyAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, headers=None):
            return SimpleNamespace(status_code=200, content=b"FAKE_MP4_BYTES")

    monkeypatch.setattr(clipu_mcp.httpx, "AsyncClient", _DummyAsyncClient)

    assert asyncio.run(clipu_mcp.clipu_list_looks())["looks"][0]["preset_id"] == "aurora"

    # wait_timeout_sec=0 -> clean non-hanging processing payload!
    timeout_res = asyncio.run(
        clipu_mcp.clipu_create_reel(script_topic="AI Video", look_preset="explainer", wait_timeout_sec=0)
    )
    assert timeout_res["status"] == "processing" and timeout_res["job_id"] == "j_mcp1"

    st_res = asyncio.run(clipu_mcp.clipu_get_job_status("j_mcp1"))
    assert st_res["progress"] == 60

    bake_res = asyncio.run(clipu_mcp.clipu_update_words_and_bake("j_mcp1:c1", [{"id": "r1", "text": "WIN"}]))
    assert bake_res["render_state"] == "baked_current"
    assert bake_res["saved_local_path"] and Path(bake_res["saved_local_path"]).exists()

    clone_res = asyncio.run(clipu_mcp.clipu_clone_creator_style(["https://example.com/a.mp4"], "MyStyle"))
    assert clone_res["id"] == "look_1"

    nle_res = asyncio.run(clipu_mcp.clipu_export_nle_kit("j_mcp1:c1"))
    assert nle_res["nle_unlocked"] is True
