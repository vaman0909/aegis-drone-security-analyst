"""FastAPI dependency providers backed by application state."""

from fastapi import Request

from app.config import Settings
from app.db import DroneSecurityRepository
from app.services import GeminiVisionService, TelemetryService, VideoProcessorService


def get_app_settings(request: Request) -> Settings:
    """Return Settings attached to FastAPI app state."""
    return request.app.state.settings


def get_repository(request: Request) -> DroneSecurityRepository:
    """Return active DroneSecurityRepository from app state."""
    return request.app.state.repository


def get_video_processor(request: Request) -> VideoProcessorService:
    """Return VideoProcessorService from app state."""
    return request.app.state.video_processor


def get_telemetry_service(request: Request) -> TelemetryService:
    """Return TelemetryService from app state."""
    return request.app.state.telemetry_service


def get_vision_service(request: Request) -> GeminiVisionService:
    """Return GeminiVisionService from app state."""
    return request.app.state.vision_service
