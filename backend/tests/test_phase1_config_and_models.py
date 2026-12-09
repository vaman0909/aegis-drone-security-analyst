"""Phase 1 verification tests for configuration, logging secret redaction, and Pydantic schemas."""

import logging

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.logging_config import SecretRedactingFilter
from app.models import (
    AlertReviewRequest,
    ConfidenceLevel,
    DetectedObject,
    FrameRecord,
    FrameSearchQuery,
    ReviewStatus,
    SimulatedTelemetryConfig,
    TelemetryRecord,
    TelemetrySourceType,
    VideoAnalysisRecord,
    VisionFrameAnalysis,
)


def test_settings_rejects_placeholder_and_masks_secret() -> None:
    placeholder = Settings(gemini_api_key="your_gemini_api_key_here")
    assert placeholder.gemini_api_key is None
    assert placeholder.is_gemini_configured is False

    configured = Settings(gemini_api_key="AIzaFakeTestKeyValue1234567890123")
    assert configured.is_gemini_configured is True
    assert "AIzaFakeTestKeyValue" not in repr(configured)


def test_logging_filter_redacts_api_keys() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Request failed with key AIzaSyDummySecretKey1234567890abcdef",
        args=(),
        exc_info=None,
    )
    SecretRedactingFilter().filter(record)
    assert "AIzaSyDummySecretKey" not in record.msg
    assert "[REDACTED_SECRET]" in record.msg


def test_telemetry_real_vs_simulated_sync() -> None:
    real_record = TelemetryRecord(
        timestamp_sec=10.5,
        clock_time="12:00:10",
        zone="garage",
        source_type=TelemetrySourceType.REAL_UPLOADED,
        is_simulated=True,  # Should be forced to False based on source_type
        simulation_profile="should_be_cleared",
    )
    assert real_record.is_simulated is False
    assert real_record.simulation_profile is None

    sim_record = TelemetryRecord(
        timestamp_sec=0.0,
        clock_time="00:01:00",
        zone="main_gate",
        source_type=TelemetrySourceType.SIMULATED,
        is_simulated=False,  # Should be forced to True based on source_type
        simulation_profile="midnight_gate_patrol",
    )
    assert sim_record.is_simulated is True
    assert sim_record.simulation_profile == "midnight_gate_patrol"


def test_telemetry_invalid_clock_time_raises() -> None:
    with pytest.raises(ValidationError):
        TelemetryRecord(
            timestamp_sec=0.0,
            clock_time="25:99:00",
            zone="main_gate",
            source_type=TelemetrySourceType.SIMULATED,
        )


def test_simulated_telemetry_config_validation() -> None:
    cfg = SimulatedTelemetryConfig(
        profile_name="midnight_gate_patrol",
        start_clock_time="00:00:00",
        default_zone="main_gate",
        altitude_m=20.0,
    )
    assert cfg.start_clock_time == "00:00:00"


def test_frame_record_populates_indexed_labels() -> None:
    telemetry = TelemetryRecord(
        timestamp_sec=4.0,
        clock_time="12:00:04",
        zone="garage",
        source_type=TelemetrySourceType.REAL_UPLOADED,
    )
    vision = VisionFrameAnalysis(
        scene_description="A blue pickup truck is parked near the garage door.",
        activity_summary="Vehicle stationary at garage entrance.",
        detected_objects=[
            DetectedObject(
                label="Truck",
                description="Blue pickup truck",
                confidence=ConfidenceLevel.HIGH,
            ),
            DetectedObject(
                label="truck",
                description="Duplicate normalized label check",
                confidence=ConfidenceLevel.MEDIUM,
            ),
            DetectedObject(
                label="Person",
                description="Blurred figure near fence",
                confidence=ConfidenceLevel.LOW,
                uncertainty_reason="Distance and motion blur prevent clothing detail.",
            ),
        ],
        visibility_conditions="daylight with slight blur",
        overall_confidence=ConfidenceLevel.MEDIUM,
        uncertainty_notes=["Person identity and truck license plate cannot be read."],
        model_name="gemini-2.5-flash",
    )
    frame = FrameRecord(
        video_id="vid_test001",
        frame_index=1,
        timestamp_sec=4.0,
        formatted_offset="00:00:04",
        telemetry=telemetry,
        vision_analysis=vision,
    )
    assert frame.indexed_labels == ["truck", "person"]


def test_alert_review_rejects_pending_decision() -> None:
    with pytest.raises(ValidationError):
        AlertReviewRequest(
            decision=ReviewStatus.PENDING_REVIEW,
            reviewer_id="operator_1",
        )

    valid = AlertReviewRequest(
        decision=ReviewStatus.CONFIRMED,
        reviewer_id="operator_1",
        reviewer_note="Confirmed suspicious loitering at gate.",
    )
    assert valid.decision == ReviewStatus.CONFIRMED


def test_frame_search_query_validates_time_range() -> None:
    with pytest.raises(ValidationError):
        FrameSearchQuery(start_sec=30.0, end_sec=10.0)

    q = FrameSearchQuery(object_label="  TRUCK ", start_sec=0.0, end_sec=30.0)
    assert q.object_label == "truck"


def test_video_analysis_record_syncs_simulated_flag() -> None:
    rec = VideoAnalysisRecord(
        filename="gate_clip.mp4",
        telemetry_source=TelemetrySourceType.SIMULATED,
        telemetry_is_simulated=False,
    )
    assert rec.telemetry_is_simulated is True
