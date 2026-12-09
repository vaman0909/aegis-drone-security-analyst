
"""Pydantic v2 domain models and API request/response schemas."""

from datetime import datetime, timezone
import re
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.enums import (
    AlertSeverity,
    ConfidenceLevel,
    ReviewStatus,
    SamplingStrategy,
    StorageMode,
    TelemetrySourceType,
    VideoProcessingStatus,
    VisionAnalysisStatus,
)

_CLOCK_TIME_REGEX = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d$")


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate compact prefixed unique identifier."""
    return f"{prefix}_{uuid4().hex[:12]}"


class TelemetryRecord(BaseModel):
    """Telemetry snapshot aligned to a specific video timestamp or ingested independently."""

    model_config = ConfigDict(str_strip_whitespace=True)

    telemetry_id: str = Field(default_factory=lambda: new_id("tel"))
    video_id: str | None = Field(default=None, max_length=64)
    drone_id: str = Field(default="drone-dock-01", min_length=1, max_length=64)
    timestamp_sec: float = Field(ge=0.0, description="Seconds elapsed from start of video.")
    recorded_at: datetime = Field(default_factory=utc_now)
    clock_time: str = Field(
        default="12:00:00",
        description="Wall-clock time (HH:MM:SS) used for time-of-day security rules.",
    )
    zone: str = Field(default="perimeter", min_length=1, max_length=100)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    altitude_m: float | None = Field(default=None, ge=0.0, le=5000.0)
    heading_deg: float | None = Field(default=None, ge=0.0, lt=360.0)
    speed_mps: float | None = Field(default=None, ge=0.0, le=150.0)
    battery_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    signal_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    flight_mode: str = Field(default="patrol", min_length=1, max_length=64)
    drone_status: str = Field(default="patrolling", min_length=1, max_length=64)
    source_type: TelemetrySourceType
    is_simulated: bool = Field(
        default=False,
        description="True only when telemetry was generated/simulated rather than supplied/embedded.",
    )
    simulation_profile: str | None = Field(default=None, max_length=100)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("clock_time")
    @classmethod
    def _validate_clock_time(cls, value: str) -> str:
        if not _CLOCK_TIME_REGEX.match(value):
            raise ValueError("clock_time must be in 24-hour HH:MM:SS format (e.g. 00:01:15)")
        return value

    @model_validator(mode="after")
    def _sync_simulated_flag(self) -> "TelemetryRecord":
        expected_simulated = self.source_type == TelemetrySourceType.SIMULATED
        self.is_simulated = expected_simulated
        if not expected_simulated:
            self.simulation_profile = None
        return self


class TelemetryIngestRequest(BaseModel):
    """Strict API request schema for ingesting real or simulated drone telemetry."""

    model_config = ConfigDict(str_strip_whitespace=True)

    video_id: str | None = Field(default=None, max_length=64)
    drone_id: str = Field(min_length=1, max_length=64)
    timestamp_sec: float = Field(ge=0.0)
    recorded_at: datetime | None = None
    clock_time: str = Field(default="12:00:00")
    zone: str = Field(default="perimeter", min_length=1, max_length=100)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    altitude_m: float = Field(ge=0.0, le=5000.0)
    speed_mps: float = Field(ge=0.0, le=150.0)
    heading_deg: float = Field(ge=0.0, lt=360.0)
    battery_pct: float = Field(ge=0.0, le=100.0)
    signal_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    flight_mode: str = Field(min_length=1, max_length=64)
    drone_status: str = Field(default="patrolling", min_length=1, max_length=64)
    source_type: TelemetrySourceType
    is_simulated: bool | None = None
    simulation_profile: str | None = Field(default=None, max_length=100)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("clock_time")
    @classmethod
    def _validate_clock_time(cls, value: str) -> str:
        if not _CLOCK_TIME_REGEX.match(value):
            raise ValueError("clock_time must be in 24-hour HH:MM:SS format (e.g. 00:01:15)")
        return value

    @model_validator(mode="after")
    def _validate_provenance_consistency(self) -> "TelemetryIngestRequest":
        expected_simulated = self.source_type == TelemetrySourceType.SIMULATED
        if self.is_simulated is not None and self.is_simulated != expected_simulated:
            raise ValueError(
                "is_simulated must match source_type: simulated telemetry cannot be labeled as real."
            )
        if expected_simulated and not self.simulation_profile:
            self.simulation_profile = "manual_simulated_ingest"
        if not expected_simulated and self.simulation_profile is not None:
            raise ValueError("simulation_profile cannot be set on real telemetry records.")
        return self

    def to_record(self) -> TelemetryRecord:
        """Convert validated ingest payload into a persisted TelemetryRecord."""
        return TelemetryRecord(
            video_id=self.video_id,
            drone_id=self.drone_id,
            timestamp_sec=self.timestamp_sec,
            recorded_at=self.recorded_at or utc_now(),
            clock_time=self.clock_time,
            zone=self.zone,
            latitude=self.latitude,
            longitude=self.longitude,
            altitude_m=self.altitude_m,
            speed_mps=self.speed_mps,
            heading_deg=self.heading_deg,
            battery_pct=self.battery_pct,
            signal_pct=self.signal_pct,
            flight_mode=self.flight_mode,
            drone_status=self.drone_status,
            source_type=self.source_type,
            is_simulated=self.source_type == TelemetrySourceType.SIMULATED,
            simulation_profile=self.simulation_profile,
            raw_metadata=self.raw_metadata,
        )


class TelemetryListResponse(BaseModel):
    """Response payload for listing stored telemetry records."""

    total: int = Field(ge=0)
    storage_mode: StorageMode
    telemetry: list[TelemetryRecord] = Field(default_factory=list)


class TelemetryIngestResponse(BaseModel):
    """Response payload after ingesting one or more telemetry records."""

    ingested_count: int = Field(ge=1)
    storage_mode: StorageMode
    persisted_to: StorageMode
    telemetry: list[TelemetryRecord] = Field(default_factory=list)


class SimulatedTelemetryConfig(BaseModel):
    """Configuration for explicitly simulated telemetry when real telemetry is absent."""

    model_config = ConfigDict(str_strip_whitespace=True)

    profile_name: str = Field(default="daytime_gate_patrol", min_length=1, max_length=100)
    start_clock_time: str = Field(default="12:00:00")
    default_zone: str = Field(default="main_gate", min_length=1, max_length=100)
    altitude_m: float = Field(default=18.0, ge=0.0, le=500.0)

    @field_validator("start_clock_time")
    @classmethod
    def _validate_start_clock(cls, value: str) -> str:
        if not _CLOCK_TIME_REGEX.match(value):
            raise ValueError("start_clock_time must be in 24-hour HH:MM:SS format")
        return value


class DetectedObject(BaseModel):
    """Single object observed by Gemini Vision in a frame."""

    model_config = ConfigDict(str_strip_whitespace=True)

    label: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=300)
    confidence: ConfidenceLevel
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    bounding_box: list[float] | dict[str, float] | None = Field(
        default=None,
        description="Optional bounding box only when explicitly supplied by the vision model.",
    )
    uncertainty_reason: str | None = Field(default=None, max_length=300)
    bounding_region: str | None = Field(default=None, max_length=120)

    @field_validator("label")
    @classmethod
    def _normalize_label(cls, value: str) -> str:
        return value.lower().strip()

    @field_validator("bounding_box")
    @classmethod
    def _validate_bounding_box(
        cls, value: list[float] | dict[str, float] | None
    ) -> list[float] | dict[str, float] | None:
        if value is None:
            return None
        if isinstance(value, list) and len(value) != 4:
            raise ValueError("bounding_box list must contain exactly 4 coordinates.")
        return value


class SecurityObservation(BaseModel):
    """Security or safety observation grounded in visual evidence from a frame."""

    model_config = ConfigDict(str_strip_whitespace=True)

    observation: str = Field(min_length=1, max_length=600)
    severity: AlertSeverity = AlertSeverity.LOW
    evidence: str = Field(min_length=1, max_length=600)
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM


class VisionFrameAnalysis(BaseModel):
    """Structured Gemini Vision analysis output for a single extracted frame."""

    model_config = ConfigDict(str_strip_whitespace=True)

    analysis_id: str = Field(default_factory=lambda: new_id("vis"))
    frame_id: str = Field(default="", max_length=64)
    video_id: str = Field(default="", max_length=64)
    timestamp_sec: float = Field(default=0.0, ge=0.0)
    scene_description: str = Field(min_length=1, max_length=1500)
    activity_summary: str = Field(default="", max_length=500)
    detected_objects: list[DetectedObject] = Field(default_factory=list)
    detected_activities: list[str] = Field(default_factory=list)
    security_observations: list[SecurityObservation] = Field(default_factory=list)
    visibility_conditions: str = Field(default="normal", min_length=1, max_length=150)
    confidence: ConfidenceLevel | None = None
    overall_confidence: ConfidenceLevel | None = None
    uncertainty_notes: list[str] = Field(default_factory=list)
    model_name: str = Field(min_length=1, max_length=120)
    analysis_version: str = Field(default="v1", min_length=1, max_length=32)
    analysis_status: VisionAnalysisStatus = VisionAnalysisStatus.SUCCESS
    error_message: str | None = Field(default=None, max_length=1000)
    analyzed_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _normalize_vision_fields(self) -> "VisionFrameAnalysis":
        resolved_conf = self.confidence or self.overall_confidence or ConfidenceLevel.UNCERTAIN
        self.confidence = resolved_conf
        self.overall_confidence = resolved_conf

        if not self.detected_activities and self.activity_summary:
            self.detected_activities = [self.activity_summary]
        elif self.detected_activities and not self.activity_summary:
            self.activity_summary = "; ".join(self.detected_activities)[:500]
        elif not self.activity_summary:
            self.activity_summary = "No specific activity noted."
        return self


class AnalyzeFramesRequest(BaseModel):
    """Optional parameters controlling Gemini Vision frame analysis execution."""

    model_config = ConfigDict(str_strip_whitespace=True)

    max_frames: int | None = Field(default=None, ge=1, le=120)
    analysis_version: str = Field(default="v1", min_length=1, max_length=32)
    only_motion_significant: bool = False
    overwrite_existing: bool = False


class AnalyzeFramesResponse(BaseModel):
    """Summary and per-frame results returned by POST /api/videos/{video_id}/analyze-frames."""

    video_id: str
    model_name: str
    analysis_version: str
    requested_frames: int = Field(ge=0)
    analyzed_count: int = Field(ge=0)
    succeeded_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    skipped_count: int = Field(ge=0)
    storage_mode: StorageMode
    persisted_to: StorageMode
    results: list[VisionFrameAnalysis] = Field(default_factory=list)


class VisionResultsListResponse(BaseModel):
    """Stored vision analysis results for GET /api/videos/{video_id}/vision-results."""

    video_id: str
    total: int = Field(ge=0)
    storage_mode: StorageMode
    results: list[VisionFrameAnalysis] = Field(default_factory=list)


class FrameRecord(BaseModel):
    """Indexed video frame combining OpenCV extraction, telemetry, and Gemini Vision results."""

    model_config = ConfigDict(str_strip_whitespace=True)

    frame_id: str = Field(default_factory=lambda: new_id("frm"))
    video_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    formatted_offset: str = Field(min_length=1, max_length=32)
    sampling_strategy: SamplingStrategy = SamplingStrategy.FIXED_INTERVAL
    motion_score: float = Field(default=0.0, ge=0.0)
    is_motion_significant: bool = False
    image_path: str | None = None
    thumbnail_base64: str | None = None
    telemetry: TelemetryRecord
    vision_analysis: VisionFrameAnalysis | None = None
    indexed_labels: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_indexed_labels(self) -> "FrameRecord":
        if self.vision_analysis and not self.indexed_labels:
            seen: list[str] = []
            for obj in self.vision_analysis.detected_objects:
                if obj.label not in seen:
                    seen.append(obj.label)
            self.indexed_labels = seen
        return self


class ActivityLogEntry(BaseModel):
    """Chronological event log generated from frame analysis and telemetry."""

    model_config = ConfigDict(str_strip_whitespace=True)

    log_id: str = Field(default_factory=lambda: new_id("log"))
    video_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0.0)
    clock_time: str
    zone: str = Field(min_length=1, max_length=100)
    telemetry_source: TelemetrySourceType
    telemetry_is_simulated: bool
    message: str = Field(min_length=1, max_length=1000)
    detected_labels: list[str] = Field(default_factory=list)
    evidence_frame_ids: list[str] = Field(default_factory=list)
    uncertainty_noted: bool = False
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("clock_time")
    @classmethod
    def _validate_log_clock(cls, value: str) -> str:
        if not _CLOCK_TIME_REGEX.match(value):
            raise ValueError("clock_time must be in 24-hour HH:MM:SS format")
        return value


class AlertEvidence(BaseModel):
    """Supporting frame and telemetry reference backing an alert or Q&A answer."""

    model_config = ConfigDict(str_strip_whitespace=True)

    frame_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0.0)
    clock_time: str
    zone: str = Field(min_length=1, max_length=100)
    observation: str = Field(min_length=1, max_length=500)
    telemetry_source: TelemetrySourceType
    telemetry_is_simulated: bool


class SecurityAlert(BaseModel):
    """Security or safety alert with recommendation, evidence, and human-in-the-loop state."""

    model_config = ConfigDict(str_strip_whitespace=True)

    alert_id: str = Field(default_factory=lambda: new_id("alt"))
    video_id: str = Field(min_length=1)
    rule_id: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    severity: AlertSeverity
    description: str = Field(min_length=1, max_length=1200)
    recommendation: str = Field(min_length=1, max_length=1000)
    requires_human_review: bool = True
    review_status: ReviewStatus = ReviewStatus.PENDING_REVIEW
    reviewer_id: str | None = Field(default=None, max_length=100)
    reviewer_note: str | None = Field(default=None, max_length=1000)
    reviewed_at: datetime | None = None
    evidence: list[AlertEvidence] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class AlertReviewRequest(BaseModel):
    """Human operator review payload for confirming, escalating, or dismissing an alert."""

    model_config = ConfigDict(str_strip_whitespace=True)

    decision: ReviewStatus
    reviewer_id: str = Field(min_length=1, max_length=100)
    reviewer_note: str | None = Field(default=None, max_length=1000)

    @field_validator("decision")
    @classmethod
    def _reject_pending_decision(cls, value: ReviewStatus) -> ReviewStatus:
        if value == ReviewStatus.PENDING_REVIEW:
            raise ValueError("Review decision must be confirmed, escalated, or dismissed.")
        return value


class VideoAnalysisRecord(BaseModel):
    """Top-level metadata and summary record for an analyzed surveillance video."""

    model_config = ConfigDict(str_strip_whitespace=True)

    video_id: str = Field(default_factory=lambda: new_id("vid"))
    filename: str = Field(min_length=1, max_length=255)
    content_type: str | None = Field(default=None, max_length=100)
    file_size_bytes: int = Field(default=0, ge=0)
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    native_fps: float = Field(default=0.0, ge=0.0)
    raw_frame_count: int = Field(default=0, ge=0)
    sampling_strategy: SamplingStrategy = SamplingStrategy.FIXED_INTERVAL
    sample_interval_sec: float = Field(default=2.0, gt=0.0)
    total_frames_extracted: int = Field(default=0, ge=0)
    total_frames_analyzed: int = Field(default=0, ge=0)
    motion_significant_frames: int = Field(default=0, ge=0)
    telemetry_source: TelemetrySourceType
    telemetry_is_simulated: bool
    status: VideoProcessingStatus = VideoProcessingStatus.PENDING
    storage_mode: StorageMode = StorageMode.MONGODB
    one_sentence_summary: str | None = Field(default=None, max_length=600)
    cross_frame_insights: list[str] = Field(default_factory=list)
    error_message: str | None = Field(default=None, max_length=1000)
    created_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def _sync_video_simulated_flag(self) -> "VideoAnalysisRecord":
        self.telemetry_is_simulated = self.telemetry_source == TelemetrySourceType.SIMULATED
        return self


class VideoListResponse(BaseModel):
    """Response payload for listing uploaded/analyzed videos."""

    total: int = Field(ge=0)
    storage_mode: StorageMode
    videos: list[VideoAnalysisRecord] = Field(default_factory=list)


class VideoUploadResponse(BaseModel):
    """Response payload returned after uploading and processing a video."""

    video: VideoAnalysisRecord
    frames: list[FrameRecord] = Field(default_factory=list)
    events_created: int = Field(default=0, ge=0)
    storage_mode: StorageMode
    persisted_to: StorageMode


class SecurityEventRecord(BaseModel):
    """Persisted security or operational event linked to video, frames, or telemetry."""

    model_config = ConfigDict(str_strip_whitespace=True)

    event_id: str = Field(default_factory=lambda: new_id("evt"))
    video_id: str | None = Field(default=None, max_length=64)
    event_type: str = Field(min_length=1, max_length=80)
    severity: AlertSeverity = AlertSeverity.LOW
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=1200)
    timestamp_sec: float = Field(default=0.0, ge=0.0)
    clock_time: str = Field(default="12:00:00")
    zone: str = Field(default="perimeter", min_length=1, max_length=100)
    frame_id: str | None = Field(default=None, max_length=64)
    motion_score: float | None = Field(default=None, ge=0.0)
    telemetry_source: TelemetrySourceType = TelemetrySourceType.SIMULATED
    telemetry_is_simulated: bool = True
    requires_human_review: bool = False
    review_status: ReviewStatus = ReviewStatus.PENDING_REVIEW
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _sync_event_simulated_flag(self) -> "SecurityEventRecord":
        self.telemetry_is_simulated = self.telemetry_source == TelemetrySourceType.SIMULATED
        return self


class SecurityEventListResponse(BaseModel):
    """Response payload for retrieving security events."""

    total: int = Field(ge=0)
    storage_mode: StorageMode
    events: list[SecurityEventRecord] = Field(default_factory=list)


class VideoAnalysisDetailResponse(BaseModel):
    """Complete analysis bundle returned for a processed video."""

    video: VideoAnalysisRecord
    frames: list[FrameRecord] = Field(default_factory=list)
    logs: list[ActivityLogEntry] = Field(default_factory=list)
    alerts: list[SecurityAlert] = Field(default_factory=list)
    storage_mode: StorageMode


class FrameSearchQuery(BaseModel):
    """Query parameters for searching indexed video frames."""

    model_config = ConfigDict(str_strip_whitespace=True)

    object_label: str | None = Field(default=None, max_length=80)
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, ge=0.0)
    zone: str | None = Field(default=None, max_length=100)
    only_uncertain: bool = False
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_time_range(self) -> "FrameSearchQuery":
        if self.start_sec is not None and self.end_sec is not None:
            if self.end_sec < self.start_sec:
                raise ValueError("end_sec must be greater than or equal to start_sec.")
        if self.object_label:
            self.object_label = self.object_label.lower().strip()
        return self


class FrameSearchResponse(BaseModel):
    """Search result payload for frame index queries."""

    video_id: str
    total_matches: int = Field(ge=0)
    storage_mode: StorageMode = StorageMode.MONGODB
    frames: list[FrameRecord] = Field(default_factory=list)


class FollowUpQuestionRequest(BaseModel):
    """User follow-up question targeting an analyzed video."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=2, max_length=1000)


class FollowUpAnswerResponse(BaseModel):
    """Evidence-grounded answer returned by the LangGraph Q&A agent."""

    video_id: str
    question: str
    answer: str
    cited_evidence: list[AlertEvidence] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    answered_at: datetime = Field(default_factory=utc_now)


class HealthResponse(BaseModel):
    """System health and dependency status without exposing secrets."""

    status: str
    app_name: str
    storage_mode: StorageMode
    mongodb_connected: bool
    mongodb_database: str
    mongodb_error: str | None = None
    gemini_configured: bool
    gemini_model: str
    timestamp: datetime = Field(default_factory=utc_now)


class ErrorResponse(BaseModel):
    """Standardized API error response payload."""

    error_code: str
    message: str
    details: dict[str, Any] | None = None
