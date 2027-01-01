"""FastAPI application entry point for ClipForge."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.billing import auth_router, billing_router
from backend.api.brand_kits import brand_kits_router
from backend.api.downloads import downloads_router
from backend.api.fonts import fonts_router
from backend.billing.credits import recover_orphaned_jobs
from backend.config import get_settings, validate_runtime_security
from backend.database import init_db
from backend.discovery.routes import autopilot_router, discovery_router
from backend.discovery.scheduler import get_autopilot_service
from backend.editorial_store import register_editorial_db_hooks
from backend.job_runner import get_job_runner
from backend.routes import router
from backend.scheduler import get_cleanup_scheduler


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    validate_runtime_security(settings)
    settings.ensure_dirs()
    await init_db()
    register_editorial_db_hooks()
    await recover_orphaned_jobs()
    runner = get_job_runner()
    await runner.start()
    autopilot = get_autopilot_service()
    if settings.is_personal_autopilot_enabled:
        await autopilot.start()
    cleanup_sched = get_cleanup_scheduler()
    await cleanup_sched.start()
    try:
        yield
    finally:
        await cleanup_sched.stop()
        if settings.is_personal_autopilot_enabled:
            await autopilot.stop()
        await runner.stop()


def create_app() -> FastAPI:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    else:
        logging.getLogger().setLevel(logging.INFO)
    settings = get_settings()
    app = FastAPI(
        title=f"{settings.app_name} API",
        version="2.0.0",
        description="Clipu — Multi-Tenant Credit-Based AI Long-to-Short Video Clipping SaaS",
        lifespan=lifespan,
    )
    amplify_origin_pattern = r"https://([a-z0-9-]+--)?clipu\.amplify\.app"
    lan_origin_pattern = (
        r"https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)(:\d+)?"
        if settings.app_env == "development"
        else None
    )
    cors_regex = (
        rf"^({amplify_origin_pattern}|{lan_origin_pattern})$"
        if lan_origin_pattern
        else rf"^{amplify_origin_pattern}$"
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_origin_regex=cors_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    app.include_router(auth_router)
    app.include_router(billing_router)
    app.include_router(brand_kits_router)
    app.include_router(fonts_router)
    app.include_router(downloads_router)
    app.include_router(discovery_router)
    app.include_router(autopilot_router)
    return app


app = create_app()
