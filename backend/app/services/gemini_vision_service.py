"""Gemini Vision API service for analyzing real extracted drone surveillance frames."""

import base64
import json
import logging
from pathlib import Path
import re
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings
from app.models import (
    AlertSeverity,
    ConfidenceLevel,
    DetectedObject,
    FrameRecord,
    SecurityObservation,
    VisionAnalysisStatus,
    VisionFrameAnalysis,
)

logger = logging.getLogger("drone_security_analyst.gemini_vision")

_SYSTEM_INSTRUCTION = (
    "You are an objective drone security vision analyst. "
    "Analyze ONLY the attached surveillance image frame. "
    "Rules:\n"
    "1. Describe strictly what is visually observable; never invent or extrapolate unseen details.\n"
    "2. Do NOT identify specific individuals or infer sensitive personal attributes "
    "(such as age, gender, race, or identity).\n"
    "3. If objects are distant, blurry, occluded, or poorly lit, lower confidence and explain "
    "the limitation clearly in uncertainty_notes.\n"
    "4. Only provide bounding_box [ymin, xmin, ymax, xmax] normalized 0-1000 when you are sure "
    "of the object location; otherwise set bounding_box to null.\n"
    "5. Respond strictly as valid JSON matching the requested schema."
)


class _GeminiDetectedObjectSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=300)
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    bounding_box: list[float] | None = Field(default=None)


class _GeminiSecurityObservationSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    observation: str = Field(min_length=1, max_length=600)
    severity: AlertSeverity = AlertSeverity.LOW
    evidence: str = Field(min_length=1, max_length=600)
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM


class _GeminiVisionPayloadSchema(BaseModel):
    """Schema requested from Gemini Vision structured JSON output."""

    model_config = ConfigDict(extra="ignore")

    scene_description: str = Field(min_length=1, max_length=1500)
    detected_objects: list[_GeminiDetectedObjectSchema] = Field(default_factory=list)
    detected_activities: list[str] = Field(default_factory=list)
    security_observations: list[_GeminiSecurityObservationSchema] = Field(default_factory=list)
    visibility_conditions: str = Field(default="unknown", min_length=1, max_length=150)
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    uncertainty_notes: list[str] = Field(default_factory=list)


class GeminiVisionError(RuntimeError):
    """Base exception for Gemini Vision client or response errors."""


class GeminiConfigurationError(GeminiVisionError):
    """Raised when GEMINI_API_KEY is missing or invalid."""


class GeminiVisionService:
    """Analyzes actual extracted JPEG frames using Google GenAI Gemini Vision."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self._settings = settings
        self._client = client
        self._sleep = sleep_fn

    @property
    def model_name(self) -> str:
        """Configured Gemini Vision model identifier."""
        return self._settings.gemini_model

    def is_configured(self) -> bool:
        """Return True when a valid-looking Gemini API key or injected client is present."""
        return self._client is not None or self._settings.is_gemini_configured

    def _get_client(self) -> Any:
        """Lazily construct the official google-genai Client without exposing secrets."""
        if self._client is not None:
            return self._client

        if not self._settings.is_gemini_configured or self._settings.gemini_api_key is None:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured in backend environment."
            )

        timeout_ms = int(self._settings.gemini_timeout_seconds * 1000)
        self._client = genai.Client(
            api_key=self._settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    @staticmethod
    def _load_frame_jpeg_bytes(frame: FrameRecord) -> bytes:
        """Load actual extracted JPEG bytes from disk (or base64 thumbnail fallback)."""
        if frame.image_path:
            path = Path(frame.image_path)
            if path.is_file():
                data = path.read_bytes()
                if data:
                    return data

        if frame.thumbnail_base64:
            try:
                data = base64.b64decode(frame.thumbnail_base64)
                if data:
                    return data
            except Exception as exc:
                raise ValueError(f"Invalid frame thumbnail base64: {exc}") from exc

        raise FileNotFoundError(
            f"No extracted JPEG image found on disk or thumbnail for frame '{frame.frame_id}'."
        )

    @staticmethod
    def _build_frame_prompt(frame: FrameRecord) -> str:
        """Construct context-aware vision prompt preserving frame & telemetry provenance."""
        tel = frame.telemetry
        tel_label = "SIMULATED" if tel.is_simulated else f"REAL ({tel.source_type.value})"
        alt_str = f"{tel.altitude_m}m" if tel.altitude_m is not None else "unknown"
        return (
            f"Analyze this drone surveillance video frame.\n"
            f"Frame timestamp: {frame.timestamp_sec}s (offset {frame.formatted_offset})\n"
            f"Motion delta score: {frame.motion_score} "
            f"(significant_motion={frame.is_motion_significant})\n"
            f"Telemetry context [{tel_label}]: zone={tel.zone}, clock_time={tel.clock_time}, "
            f"altitude={alt_str}, drone_status={tel.drone_status}.\n"
            "Return JSON with scene_description, detected_objects, detected_activities, "
            "security_observations, visibility_conditions, confidence, and uncertainty_notes."
        )

    @staticmethod
    def _extract_json_text(response: Any) -> str:
        """Extract raw text from a google-genai GenerateContentResponse safely."""
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()

        candidates = getattr(response, "candidates", None)
        if candidates:
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) if content else None
                if parts:
                    for part in parts:
                        part_text = getattr(part, "text", None)
                        if isinstance(part_text, str) and part_text.strip():
                            return part_text.strip()
        raise ValueError("Gemini response contained no text payload.")

    @classmethod
    def parse_response_payload(cls, response: Any) -> _GeminiVisionPayloadSchema:
        """Parse and validate Gemini response JSON into _GeminiVisionPayloadSchema."""
        parsed_attr = getattr(response, "parsed", None)
        if isinstance(parsed_attr, _GeminiVisionPayloadSchema):
            return parsed_attr
        if isinstance(parsed_attr, dict):
            return _GeminiVisionPayloadSchema.model_validate(parsed_attr)

        raw_text = cls._extract_json_text(response)
        # Strip optional markdown code fences
        fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw_text, flags=re.DOTALL)
        cleaned = fence_match.group(1) if fence_match else raw_text

        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Gemini JSON response must be a JSON object.")
        return _GeminiVisionPayloadSchema.model_validate(data)

    @staticmethod
    def _is_retryable_api_error(exc: Exception) -> bool:
        """Determine whether an API or transport error should be retried."""
        if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
            return True
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            if status_code in (401, 403):
                return False
            if status_code in (408, 429, 500, 502, 503, 504):
                return True
        if isinstance(exc, genai_errors.ServerError):
            return True
        if isinstance(exc, genai_errors.ClientError):
            return status_code == 429
        return "timeout" in str(exc).lower() or "rate" in str(exc).lower()

    @staticmethod
    def _is_model_unavailable_error(exc: Exception) -> bool:
        """Detect 404 model-unavailable/deprecated errors eligible for fallback model."""
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if status_code != 404:
            return False
        msg = str(exc).lower()
        return (
            "no longer available" in msg
            or "not found" in msg
            or "not supported" in msg
        )

    @staticmethod
    def _sanitize_error_message(exc: Exception) -> str:
        """Produce clear, non-secret error text for failed frame analyses."""
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if status_code in (401, 403):
            return (
                f"Gemini API authentication/authorization error (HTTP {status_code}). "
                "Verify GEMINI_API_KEY configuration."
            )
        if status_code == 429:
            return "Gemini API rate limit exceeded (HTTP 429)."
        msg = str(exc).strip() or exc.__class__.__name__
        return re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED_SECRET]", msg)[:950]

    def _failed_analysis(
        self,
        frame: FrameRecord,
        analysis_version: str,
        error_message: str,
        model_used: str | None = None,
    ) -> VisionFrameAnalysis:
        """Build an explicit FAILED VisionFrameAnalysis without fabricating detections."""
        return VisionFrameAnalysis(
            frame_id=frame.frame_id,
            video_id=frame.video_id,
            timestamp_sec=frame.timestamp_sec,
            scene_description="Vision analysis failed; no visual description produced.",
            detected_objects=[],
            detected_activities=[],
            security_observations=[],
            visibility_conditions="unknown",
            confidence=ConfidenceLevel.UNCERTAIN,
            uncertainty_notes=[f"Analysis failed: {error_message}"],
            model_name=model_used or self.model_name,
            analysis_version=analysis_version,
            analysis_status=VisionAnalysisStatus.FAILED,
            error_message=error_message,
        )

    def analyze_frame(
        self,
        frame: FrameRecord,
        analysis_version: str = "v1",
    ) -> VisionFrameAnalysis:
        """Analyze a single extracted FrameRecord with real Gemini Vision and retries."""
        try:
            image_bytes = self._load_frame_jpeg_bytes(frame)
            client = self._get_client()
        except (FileNotFoundError, ValueError, GeminiConfigurationError) as exc:
            err_msg = self._sanitize_error_message(exc)
            logger.error("Pre-flight error for frame %s: %s", frame.frame_id, err_msg)
            return self._failed_analysis(frame, analysis_version, err_msg)

        prompt = self._build_frame_prompt(frame)
        contents = [
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            prompt,
        ]
        config = types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=_GeminiVisionPayloadSchema,
        )

        candidate_models = [self.model_name, *self._settings.gemini_fallback_model_list]
        max_attempts = 1 + self._settings.gemini_max_retries
        last_error: Exception | None = None
        last_model_tried = self.model_name

        for model_idx, active_model in enumerate(candidate_models):
            last_model_tried = active_model
            switch_to_fallback = False

            for attempt in range(max_attempts):
                try:
                    response = client.models.generate_content(
                        model=active_model,
                        contents=contents,
                        config=config,
                    )
                    payload = self.parse_response_payload(response)

                    detected_objects = [
                        DetectedObject(
                            label=obj.label,
                            description=obj.description,
                            confidence=obj.confidence,
                            bounding_box=obj.bounding_box,
                        )
                        for obj in payload.detected_objects
                    ]
                    observations = [
                        SecurityObservation(
                            observation=obs.observation,
                            severity=obs.severity,
                            evidence=obs.evidence,
                            confidence=obs.confidence,
                        )
                        for obs in payload.security_observations
                    ]

                    uncertainty_notes = list(payload.uncertainty_notes)
                    if active_model != self.model_name:
                        uncertainty_notes.append(
                            f"Fallback model '{active_model}' used because configured model "
                            f"'{self.model_name}' was unavailable (HTTP 404)."
                        )

                    return VisionFrameAnalysis(
                        frame_id=frame.frame_id,
                        video_id=frame.video_id,
                        timestamp_sec=frame.timestamp_sec,
                        scene_description=payload.scene_description,
                        detected_objects=detected_objects,
                        detected_activities=payload.detected_activities,
                        security_observations=observations,
                        visibility_conditions=payload.visibility_conditions,
                        confidence=payload.confidence,
                        uncertainty_notes=uncertainty_notes,
                        model_name=active_model,
                        analysis_version=analysis_version,
                        analysis_status=VisionAnalysisStatus.SUCCESS,
                    )

                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    err_msg = f"Malformed Gemini JSON response: {self._sanitize_error_message(exc)}"
                    logger.warning("Frame %s response validation failed: %s", frame.frame_id, err_msg)
                    return self._failed_analysis(frame, analysis_version, err_msg, active_model)

                except Exception as exc:
                    last_error = exc
                    has_fallback = model_idx < len(candidate_models) - 1
                    if has_fallback and self._is_model_unavailable_error(exc):
                        next_model = candidate_models[model_idx + 1]
                        logger.warning(
                            "Configured Gemini model '%s' returned 404 unavailable; falling back to '%s'.",
                            active_model,
                            next_model,
                        )
                        switch_to_fallback = True
                        break

                    should_retry = (
                        attempt < max_attempts - 1 and self._is_retryable_api_error(exc)
                    )
                    if should_retry:
                        backoff = min(8.0, 1.0 * (2**attempt))
                        logger.warning(
                            "Retryable Gemini error on frame %s (model=%s, attempt %d/%d): %s. Sleeping %.1fs.",
                            frame.frame_id,
                            active_model,
                            attempt + 1,
                            max_attempts,
                            self._sanitize_error_message(exc),
                            backoff,
                        )
                        self._sleep(backoff)
                        continue
                    if has_fallback and self._is_retryable_api_error(exc):
                        next_model = candidate_models[model_idx + 1]
                        logger.warning(
                            "Gemini model '%s' exhausted retries with transient error; trying fallback '%s'.",
                            active_model,
                            next_model,
                        )
                        switch_to_fallback = True
                    break

            if not switch_to_fallback:
                break

        err_msg = self._sanitize_error_message(
            last_error if last_error is not None else RuntimeError("Unknown Gemini API failure")
        )
        logger.error("Gemini Vision failed on frame %s: %s", frame.frame_id, err_msg)
        return self._failed_analysis(frame, analysis_version, err_msg, last_model_tried)
