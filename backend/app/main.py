"""FastAPI application entrypoint for Drone Security Analyst."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api import router
from app.config import Settings, get_settings
from app.db import DroneSecurityRepository
from app.logging_config import configure_logging
from app.models import ErrorResponse
from app.services import (
    GeminiVisionService,
    TelemetryService,
    VideoProcessorService,
    VideoValidationError,
)


def create_app(
    settings_override: Settings | None = None,
    force_memory_fallback: bool = False,
    vision_service_override: GeminiVisionService | None = None,
) -> FastAPI:
    """Build and configure FastAPI application instance."""
    settings = settings_override or get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("drone_security_analyst.main")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        settings.ensure_runtime_directories()
        repository = DroneSecurityRepository(
            settings=settings,
            force_fallback=force_memory_fallback,
        )
        application.state.settings = settings
        application.state.repository = repository
        application.state.video_processor = VideoProcessorService(settings=settings)
        application.state.telemetry_service = TelemetryService()
        application.state.vision_service = vision_service_override or GeminiVisionService(
            settings=settings
        )

        mode, connected, err = repository.check_health()
        logger.info(
            "Started %s v%s | storage_mode=%s | mongodb_connected=%s | gemini_configured=%s",
            settings.app_name,
            __version__,
            mode.value,
            connected,
            settings.is_gemini_configured,
        )
        if err:
            logger.warning("Startup storage notice: %s", err)
        try:
            yield
        finally:
            repository.close()
            logger.info("Shut down %s cleanly.", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Backend API for Drone Security Analyst video, telemetry, and agentic analysis.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(VideoValidationError)
    async def handle_video_validation_error(
        request: Request, exc: VideoValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error_code="VIDEO_VALIDATION_ERROR",
                message=str(exc),
            ).model_dump(),
        )

    app.include_router(router)
    return app


app = create_app()
