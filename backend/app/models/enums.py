"""Enumerations for telemetry provenance, vision uncertainty, security alerts, and system state."""

from enum import Enum


class TelemetrySourceType(str, Enum):
    """Explicit provenance of drone telemetry to distinguish real vs simulated data."""

    REAL_EMBEDDED = "real_embedded"
    REAL_UPLOADED = "real_uploaded"
    SIMULATED = "simulated"


class ConfidenceLevel(str, Enum):
    """Confidence tier reported by Gemini Vision or reasoning components."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNCERTAIN = "uncertain"


class AlertSeverity(str, Enum):
    """Security and safety alert severity levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ReviewStatus(str, Enum):
    """Human-in-the-loop review state for security alerts."""

    PENDING_REVIEW = "pending_review"
    CONFIRMED = "confirmed"
    ESCALATED = "escalated"
    DISMISSED = "dismissed"


class StorageMode(str, Enum):
    """Active persistence backend mode."""

    MONGODB = "mongodb"
    IN_MEMORY_FALLBACK = "in_memory_fallback"


class VideoProcessingStatus(str, Enum):
    """Lifecycle status of a video analysis job."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SamplingStrategy(str, Enum):
    """Frame extraction strategy for comparing fixed-interval vs motion-based sampling."""

    FIXED_INTERVAL = "fixed_interval"
    MOTION_BASED = "motion_based"


class VisionAnalysisStatus(str, Enum):
    """Execution status of Gemini Vision analysis for an individual frame."""

    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"

