
"""FastAPI routes for the Drone Security Analyst."""

import json
import logging
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from pydantic import ValidationError

from app.api.dependencies import (
    get_app_settings,
    get_repository,
    get_telemetry_service,
    get_video_processor,
    get_vision_service,
)
from app.config import Settings
from app.db import DroneSecurityRepository
from app.models import (
    AlertReviewRequest,
    AlertSeverity,
    AnalyzeFramesRequest,
    AnalyzeFramesResponse,
    FrameRecord,
    FrameSearchResponse,
    HealthResponse,
    ReviewStatus,
    SamplingStrategy,
    SecurityAlert,
    SecurityEventListResponse,
    SecurityEventRecord,
    SimulatedTelemetryConfig,
    StorageMode,
    TelemetryIngestRequest,
    TelemetryIngestResponse,
    TelemetryListResponse,
    TelemetryRecord,
    TelemetrySourceType,
    VideoAnalysisRecord,
    VideoListResponse,
    VideoProcessingStatus,
    VideoUploadResponse,
    VisionAnalysisStatus,
    VisionFrameAnalysis,
    VisionResultsListResponse,
)
from app.models.schemas import new_id, utc_now
from app.services import (
    GeminiVisionService,
    TelemetryService,
    VideoProcessorService,
    VideoValidationError,
)
from app.services.video_analysis_loader import load_video_analysis_state
from app.services.video_analysis_graph import build_video_analysis_graph
from app.services.video_qa_service import (
    VideoQAConfigurationError,
    VideoQAError,
    VideoQARequest,
    VideoQAService,
)

logger = logging.getLogger("drone_security_analyst.api")

router = APIRouter(prefix="/api", tags=["Drone Security Analyst"])


# ------------------------------------------------------------------
# Health
# ------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
)
def get_health(
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
) -> HealthResponse:
    """Report API and database health."""

    storage_mode, mongo_ok, mongo_err = repository.check_health()

    return HealthResponse(
        status="ok" if mongo_ok else "degraded",
        app_name=settings.app_name,
        storage_mode=storage_mode,
        mongodb_connected=mongo_ok,
        mongodb_database=settings.mongodb_db_name,
        mongodb_error=mongo_err,
        gemini_configured=settings.is_gemini_configured,
        gemini_model=settings.gemini_model,
    )


# ------------------------------------------------------------------
# Video Upload and Processing
# ------------------------------------------------------------------

@router.post(
    "/videos/upload",
    response_model=VideoUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_and_process_video(
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    video_processor: Annotated[VideoProcessorService, Depends(get_video_processor)],
    telemetry_service: Annotated[TelemetryService, Depends(get_telemetry_service)],
    file: UploadFile = File(...),
    sampling_strategy: SamplingStrategy = Form(
        SamplingStrategy.FIXED_INTERVAL
    ),
    sample_interval_sec: float | None = Form(default=None, gt=0.1, le=60.0),
    max_frames: int | None = Form(default=None, ge=1, le=120),
    motion_threshold: float | None = Form(default=None, ge=0.0, le=255.0),
    drone_id: str = Form(default="sim-drone-01"),
    zone: str = Form(default="main_gate"),
    start_clock_time: str = Form(default="12:00:00"),
    telemetry_profile: str = Form(default="daytime_gate_patrol"),
    telemetry_json: str | None = Form(default=None),
) -> VideoUploadResponse:
    """Upload a video, extract frames, and persist video data."""

    filename = file.filename or ""
    raw_bytes = await file.read()
    file_size_bytes = len(raw_bytes)

    try:
        ext = video_processor.validate_upload_metadata(
            filename,
            file_size_bytes,
        )
    except VideoValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    video_id = new_id("vid")
    settings.ensure_runtime_directories()

    safe_upload_path = settings.upload_dir / f"{video_id}{ext}"
    safe_upload_path.write_bytes(raw_bytes)

    supplied_telemetry: list[TelemetryRecord] | None = None

    if telemetry_json and telemetry_json.strip():
        try:
            parsed = json.loads(telemetry_json)
            raw_list = parsed if isinstance(parsed, list) else [parsed]

            if not raw_list:
                raise ValueError("telemetry_json list cannot be empty.")

            validated_reqs = [
                TelemetryIngestRequest.model_validate(item)
                for item in raw_list
            ]

            supplied_telemetry = (
                telemetry_service.validate_ingest_batch(validated_reqs)
            )

        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            safe_upload_path.unlink(missing_ok=True)

            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid telemetry_json payload: {exc}",
            ) from exc

    try:
        sim_config = SimulatedTelemetryConfig(
            profile_name=telemetry_profile,
            start_clock_time=start_clock_time,
            default_zone=zone,
        )
    except ValidationError as exc:
        safe_upload_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid simulated telemetry configuration: {exc}",
        ) from exc

    try:
        extraction = video_processor.process_video(
            video_id=video_id,
            video_path=safe_upload_path,
            sampling_strategy=sampling_strategy,
            sample_interval_sec=sample_interval_sec,
            max_frames=max_frames,
            motion_threshold=motion_threshold,
        )
    except VideoValidationError as exc:
        safe_upload_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    timestamps = [
        frame.timestamp_sec for frame in extraction.frames
    ]

    if supplied_telemetry is not None:
        aligned_telemetry = (
            telemetry_service.align_real_telemetry_to_timestamps(
                video_id=video_id,
                timestamps_sec=timestamps,
                real_records=supplied_telemetry,
                fallback_drone_id=drone_id,
            )
        )
        telemetry_source = aligned_telemetry[0].source_type

    else:
        aligned_telemetry = (
            telemetry_service.generate_simulated_telemetry_for_timestamps(
                video_id=video_id,
                timestamps_sec=timestamps,
                drone_id=drone_id,
                config=sim_config,
            )
        )
        telemetry_source = TelemetrySourceType.SIMULATED

    frame_records: list[FrameRecord] = []
    events: list[SecurityEventRecord] = []

    for extracted, tel in zip(
        extraction.frames,
        aligned_telemetry,
    ):
        frame_record = FrameRecord(
            video_id=video_id,
            frame_index=extracted.frame_index,
            timestamp_sec=extracted.timestamp_sec,
            formatted_offset=extracted.formatted_offset,
            sampling_strategy=extracted.sampling_strategy,
            motion_score=extracted.motion_score,
            is_motion_significant=extracted.is_motion_significant,
            image_path=extracted.image_path,
            thumbnail_base64=extracted.thumbnail_base64,
            telemetry=tel,
        )

        frame_records.append(frame_record)

        if extracted.is_motion_significant:
            events.append(
                SecurityEventRecord(
                    video_id=video_id,
                    event_type="significant_motion_detected",
                    severity=AlertSeverity.MEDIUM,
                    title=f"Motion spike detected in {tel.zone}",
                    description=(
                        f"OpenCV motion delta {extracted.motion_score:.2f} "
                        f"exceeded threshold at offset "
                        f"{extracted.formatted_offset} ({tel.clock_time})."
                    ),
                    timestamp_sec=extracted.timestamp_sec,
                    clock_time=tel.clock_time,
                    zone=tel.zone,
                    frame_id=frame_record.frame_id,
                    motion_score=extracted.motion_score,
                    telemetry_source=tel.source_type,
                    telemetry_is_simulated=tel.is_simulated,
                    requires_human_review=False,
                    metadata={
                        "sampling_strategy": (
                            extracted.sampling_strategy.value
                        ),
                        "drone_id": tel.drone_id,
                    },
                )
            )

    motion_sig_count = sum(
        1 for frame in frame_records
        if frame.is_motion_significant
    )

    first_clock = (
        aligned_telemetry[0].clock_time
        if aligned_telemetry
        else start_clock_time
    )

    events.insert(
        0,
        SecurityEventRecord(
            video_id=video_id,
            event_type="video_ingested",
            severity=AlertSeverity.LOW,
            title=f"Video '{Path(filename).name}' ingested and indexed",
            description=(
                f"Extracted {len(frame_records)} timestamped frames "
                f"({motion_sig_count} with significant motion) "
                f"using {sampling_strategy.value}."
            ),
            timestamp_sec=0.0,
            clock_time=first_clock,
            zone=zone,
            telemetry_source=telemetry_source,
            telemetry_is_simulated=(
                telemetry_source == TelemetrySourceType.SIMULATED
            ),
            requires_human_review=False,
            metadata={
                "width": extraction.metadata.width,
                "height": extraction.metadata.height,
                "duration_sec": extraction.metadata.duration_sec,
            },
        ),
    )

    video_record = VideoAnalysisRecord(
        video_id=video_id,
        filename=Path(filename).name,
        content_type=file.content_type,
        file_size_bytes=file_size_bytes,
        width=extraction.metadata.width,
        height=extraction.metadata.height,
        duration_sec=extraction.metadata.duration_sec,
        native_fps=extraction.metadata.native_fps,
        raw_frame_count=extraction.metadata.raw_frame_count,
        sampling_strategy=sampling_strategy,
        sample_interval_sec=(
            sample_interval_sec or settings.frame_sample_seconds
        ),
        total_frames_extracted=len(frame_records),
        total_frames_analyzed=0,
        motion_significant_frames=motion_sig_count,
        telemetry_source=telemetry_source,
        telemetry_is_simulated=(
            telemetry_source == TelemetrySourceType.SIMULATED
        ),
        status=VideoProcessingStatus.COMPLETED,
        completed_at=utc_now(),
    )

    saved_video, vid_mode = repository.save_video(video_record)
    _, frm_mode = repository.save_frames(frame_records)
    _, tel_mode = repository.save_telemetry_many(aligned_telemetry)
    saved_events, evt_mode = repository.save_security_events(events)

    modes_used = {
        vid_mode,
        frm_mode,
        tel_mode,
        evt_mode,
    }

    actual_mode = (
        StorageMode.MONGODB
        if modes_used == {StorageMode.MONGODB}
        else StorageMode.IN_MEMORY_FALLBACK
    )

    if saved_video.storage_mode != actual_mode:
        updated, _ = repository.update_video(
            video_id,
            {"storage_mode": actual_mode.value},
        )

        if updated:
            saved_video = updated

    return VideoUploadResponse(
        video=saved_video,
        frames=frame_records,
        events_created=len(saved_events),
        storage_mode=actual_mode,
        persisted_to=actual_mode,
    )


# ------------------------------------------------------------------
# List Videos
# ------------------------------------------------------------------

@router.get(
    "/videos",
    response_model=VideoListResponse,
    status_code=status.HTTP_200_OK,
)
def list_videos(
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    limit: int = Query(default=50, ge=1, le=200),
) -> VideoListResponse:
    """List uploaded videos."""

    videos, storage_mode = repository.list_videos(limit=limit)

    return VideoListResponse(
        total=len(videos),
        storage_mode=storage_mode,
        videos=videos,
    )


# ------------------------------------------------------------------
# Video Frames
# ------------------------------------------------------------------

@router.get(
    "/videos/{video_id}/frames",
    response_model=FrameSearchResponse,
    status_code=status.HTTP_200_OK,
)
def get_video_frames(
    video_id: str,
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    start_sec: float | None = Query(default=None, ge=0.0),
    end_sec: float | None = Query(default=None, ge=0.0),
    min_motion_score: float | None = Query(default=None, ge=0.0),
    only_motion_significant: bool = Query(default=False),
    object_label: str | None = Query(default=None, max_length=80),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> FrameSearchResponse:
    """Retrieve extracted frames with optional filters."""

    if (
        start_sec is not None
        and end_sec is not None
        and end_sec < start_sec
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="end_sec must be greater than or equal to start_sec.",
        )

    video, _ = repository.get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video '{video_id}' not found.",
        )

    frames, total_matches, storage_mode = (
        repository.get_frames_by_video(
            video_id=video_id,
            start_sec=start_sec,
            end_sec=end_sec,
            min_motion_score=min_motion_score,
            only_motion_significant=only_motion_significant,
            object_label=object_label,
            limit=limit,
            offset=offset,
        )
    )

    return FrameSearchResponse(
        video_id=video_id,
        total_matches=total_matches,
        storage_mode=storage_mode,
        frames=frames,
    )


# ------------------------------------------------------------------
# Telemetry
# ------------------------------------------------------------------

@router.get(
    "/telemetry",
    response_model=TelemetryListResponse,
    status_code=status.HTTP_200_OK,
)
def get_telemetry(
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    video_id: str | None = Query(default=None),
    drone_id: str | None = Query(default=None),
    source_type: TelemetrySourceType | None = Query(default=None),
    is_simulated: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> TelemetryListResponse:
    """Retrieve telemetry records."""

    records, storage_mode = repository.list_telemetry(
        video_id=video_id,
        drone_id=drone_id,
        source_type=source_type,
        is_simulated=is_simulated,
        limit=limit,
    )

    return TelemetryListResponse(
        total=len(records),
        storage_mode=storage_mode,
        telemetry=records,
    )


@router.post(
    "/telemetry",
    response_model=TelemetryIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_telemetry(
    payload: TelemetryIngestRequest | list[TelemetryIngestRequest],
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    telemetry_service: Annotated[TelemetryService, Depends(get_telemetry_service)],
) -> TelemetryIngestResponse:
    """Validate and persist telemetry records."""

    requests = payload if isinstance(payload, list) else [payload]

    if not requests:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Telemetry payload list cannot be empty.",
        )

    records = telemetry_service.validate_ingest_batch(requests)

    saved, storage_mode = repository.save_telemetry_many(records)

    return TelemetryIngestResponse(
        ingested_count=len(saved),
        storage_mode=storage_mode,
        persisted_to=storage_mode,
        telemetry=saved,
    )


# ------------------------------------------------------------------
# Security Events
# ------------------------------------------------------------------

@router.get(
    "/events",
    response_model=SecurityEventListResponse,
    status_code=status.HTTP_200_OK,
)
def get_events(
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    video_id: str | None = Query(default=None),
    severity: AlertSeverity | None = Query(default=None),
    event_type: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> SecurityEventListResponse:
    """Retrieve security and motion events."""

    events, storage_mode = repository.list_security_events(
        video_id=video_id,
        severity=severity,
        event_type=event_type,
        limit=limit,
    )

    return SecurityEventListResponse(
        total=len(events),
        storage_mode=storage_mode,
        events=events,
    )


# ------------------------------------------------------------------
# Gemini Vision Frame Analysis
# ------------------------------------------------------------------

@router.post(
    "/videos/{video_id}/analyze-frames",
    response_model=AnalyzeFramesResponse,
    status_code=status.HTTP_200_OK,
)
def analyze_video_frames(
    video_id: str,
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    vision_service: Annotated[GeminiVisionService, Depends(get_vision_service)],
    request: AnalyzeFramesRequest | None = Body(default=None),
) -> AnalyzeFramesResponse:
    """Run Gemini Vision analysis on extracted frames."""

    video, _ = repository.get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video '{video_id}' not found.",
        )

    if not vision_service.is_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GEMINI_API_KEY is not configured in backend environment.",
        )

    params = request or AnalyzeFramesRequest()

    frame_limit = min(
        params.max_frames or settings.max_frames_per_video,
        settings.max_frames_per_video,
    )

    frames, _, _ = repository.get_frames_by_video(
        video_id=video_id,
        only_motion_significant=params.only_motion_significant,
        limit=frame_limit,
        offset=0,
    )

    if not frames:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"No extracted frames found matching criteria "
                f"for video '{video_id}'."
            ),
        )

    existing_analyses, _ = repository.list_vision_analyses(
        video_id=video_id,
        analysis_version=params.analysis_version,
        limit=500,
    )

    existing_success_by_frame = {
        item.frame_id: item
        for item in existing_analyses
        if item.analysis_status == VisionAnalysisStatus.SUCCESS
    }

    to_persist: list[VisionFrameAnalysis] = []
    all_returned: list[VisionFrameAnalysis] = []

    succeeded_count = 0
    failed_count = 0
    skipped_count = 0

    for frame in frames:
        if (
            not params.overwrite_existing
            and frame.frame_id in existing_success_by_frame
        ):
            existing_item = existing_success_by_frame[frame.frame_id]

            skipped_item = existing_item.model_copy(
                update={
                    "analysis_status": VisionAnalysisStatus.SKIPPED
                }
            )

            all_returned.append(skipped_item)
            skipped_count += 1
            continue

        analysis = vision_service.analyze_frame(
            frame=frame,
            analysis_version=params.analysis_version,
        )

        to_persist.append(analysis)
        all_returned.append(analysis)

        if analysis.analysis_status == VisionAnalysisStatus.SUCCESS:
            succeeded_count += 1
        else:
            failed_count += 1

    if to_persist:
        _, storage_mode = repository.save_vision_analyses(to_persist)
    else:
        storage_mode, _, _ = repository.check_health()

    stored_successes, _ = repository.list_vision_analyses(
        video_id=video_id,
        status_filter=VisionAnalysisStatus.SUCCESS,
        limit=500,
    )

    repository.update_video(
        video_id,
        {
            "total_frames_analyzed": len(
                {item.frame_id for item in stored_successes}
            )
        },
    )

    actual_model_name = (
        next(
            (
                item.model_name
                for item in all_returned
                if item.analysis_status == VisionAnalysisStatus.SUCCESS
            ),
            None,
        )
        or (
            all_returned[0].model_name
            if all_returned
            else vision_service.model_name
        )
    )

    return AnalyzeFramesResponse(
        video_id=video_id,
        model_name=actual_model_name,
        analysis_version=params.analysis_version,
        requested_frames=len(frames),
        analyzed_count=len(to_persist),
        succeeded_count=succeeded_count,
        failed_count=failed_count,
        skipped_count=skipped_count,
        storage_mode=storage_mode,
        persisted_to=storage_mode,
        results=all_returned,
    )


# ------------------------------------------------------------------
# LangGraph Video Analysis and Alert Generation
# ------------------------------------------------------------------

@router.post(
    "/videos/{video_id}/analyze",
    status_code=status.HTTP_200_OK,
)
def analyze_video_with_langgraph(
    video_id: str,
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
) -> dict:
    """Run LangGraph analysis and persist generated security alerts."""

    try:
        initial_state = load_video_analysis_state(
            repository=repository,
            video_id=video_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    try:
        graph = build_video_analysis_graph()
        result = graph.invoke(initial_state)
    except Exception as exc:
        logger.exception(
            "LangGraph analysis failed for video %s",
            video_id,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "LangGraph video analysis failed. "
                "Check backend logs for details."
            ),
        ) from exc

    alerts_to_save: list[SecurityAlert] = []

    for item in result.get("security_alerts", []):
        try:
            severity = AlertSeverity(
                str(item.get("severity", "LOW")).upper()
            )
        except ValueError:
            severity = AlertSeverity.LOW

        alerts_to_save.append(
            SecurityAlert(
                video_id=video_id,
                rule_id="langgraph_security_observation",
                title=f"Security observation: {severity.value}",
                severity=severity,
                description=str(
                    item.get(
                        "description",
                        "Security observation requires review.",
                    )
                ),
                recommendation=(
                    "A human reviewer should inspect the supporting "
                    "video frame and verify the observation."
                ),
                requires_human_review=True,
                review_status=ReviewStatus.PENDING_REVIEW,
                uncertainty_notes=[
                    "Automated observation requiring human verification."
                ],
            )
        )

    if alerts_to_save:
        saved_alerts, alert_storage_mode = (
            repository.save_security_alerts(alerts_to_save)
        )
    else:
        saved_alerts = []
        alert_storage_mode, _, _ = repository.check_health()

    return {
        "video_id": video_id,
        "storage_modes": initial_state.get("storage_modes", {}),
        "total_frames_available": initial_state.get(
            "total_frames_available",
            0,
        ),
        "analyzed_frames": len(
            result.get("validated_evidence", [])
        ),
        "cross_frame_findings": result.get(
            "cross_frame_findings",
            [],
        ),
        "security_alerts": result.get("security_alerts", []),
        "persisted_alerts": [
            alert.model_dump(mode="json")
            for alert in saved_alerts
        ],
        "alerts_saved": len(saved_alerts),
        "alert_storage_mode": alert_storage_mode.value,
        "recommendations": result.get("recommendations", []),
        "video_summary": result.get("video_summary", ""),
        "errors": result.get("errors", []),
        "human_review_required": True,
    }


# ------------------------------------------------------------------
# Gemini Vision Results
# ------------------------------------------------------------------

@router.get(
    "/videos/{video_id}/vision-results",
    response_model=VisionResultsListResponse,
    status_code=status.HTTP_200_OK,
)
def get_video_vision_results(
    video_id: str,
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    analysis_version: str | None = Query(default=None),
    status_filter: VisionAnalysisStatus | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
) -> VisionResultsListResponse:
    """Retrieve stored Gemini Vision analyses."""

    video, _ = repository.get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video '{video_id}' not found.",
        )

    results, storage_mode = repository.list_vision_analyses(
        video_id=video_id,
        analysis_version=analysis_version,
        status_filter=status_filter,
        limit=limit,
    )

    return VisionResultsListResponse(
        video_id=video_id,
        total=len(results),
        storage_mode=storage_mode,
        results=results,
    )


# ------------------------------------------------------------------
# Security Alerts
# ------------------------------------------------------------------

@router.get(
    "/alerts",
    status_code=status.HTTP_200_OK,
)
def get_security_alerts(
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
    video_id: str | None = Query(default=None),
    severity: AlertSeverity | None = Query(default=None),
    review_status: ReviewStatus | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict:
    """List security alerts with optional filters."""

    alerts, storage_mode = repository.list_security_alerts(
        video_id=video_id,
        severity=severity,
        review_status=review_status,
        limit=limit,
    )

    return {
        "total": len(alerts),
        "storage_mode": storage_mode.value,
        "alerts": [
            alert.model_dump(mode="json")
            for alert in alerts
        ],
    }


@router.get(
    "/alerts/{alert_id}",
    status_code=status.HTTP_200_OK,
)
def get_security_alert(
    alert_id: str,
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
) -> dict:
    """Retrieve one security alert."""

    alert, storage_mode = repository.get_security_alert(alert_id)

    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert '{alert_id}' not found.",
        )

    return {
        "storage_mode": storage_mode.value,
        "alert": alert.model_dump(mode="json"),
    }


# ------------------------------------------------------------------
# Human Review
# ------------------------------------------------------------------

@router.post(
    "/alerts/{alert_id}/review",
    status_code=status.HTTP_200_OK,
)
def review_security_alert(
    alert_id: str,
    request: AlertReviewRequest,
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
) -> dict:
    """Record a human decision on a security alert."""

    alert, storage_mode = repository.review_security_alert(
        alert_id=alert_id,
        request=request,
    )

    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert '{alert_id}' not found.",
        )

    return {
        "message": "Human review decision saved.",
        "storage_mode": storage_mode.value,
        "alert": alert.model_dump(mode="json"),
    }


# ------------------------------------------------------------------
# Video QA Agent
# ------------------------------------------------------------------



@router.post(
    "/videos/{video_id}/ask",
    status_code=status.HTTP_200_OK,
)
def ask_video_question(
    video_id: str,
    request: VideoQARequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DroneSecurityRepository, Depends(get_repository)],
) -> dict:
    """Answer questions using stored video analysis and evidence."""

    video, video_mode = repository.get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video '{video_id}' not found.",
        )

    if not settings.is_gemini_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini API is not configured.",
        )

    frames, total_frames, frame_mode = (
        repository.get_frames_by_video(video_id=video_id, limit=20)
    )

    vision_results, vision_mode = repository.list_vision_analyses(
        video_id=video_id,
        limit=50,
    )

    alerts, alert_mode = repository.list_security_alerts(
        video_id=video_id,
        limit=50,
    )

    events, event_mode = repository.list_security_events(
        video_id=video_id,
        limit=50,
    )

    telemetry, telemetry_mode = repository.list_telemetry(
        video_id=video_id,
        limit=50,
    )

    def safe_dump(record):
        return record.model_dump(
            mode="json",
            exclude={
                "thumbnail_base64",
                "image_base64",
                "image_bytes",
                "jpeg_bytes",
            },
        )

    alert_status_counts = {
        "pending_review": 0,
        "confirmed": 0,
        "escalated": 0,
        "dismissed": 0,
    }

    for alert in alerts:
        raw_status = alert.review_status
        status_value = (
            raw_status.value
            if hasattr(raw_status, "value")
            else str(raw_status)
        )

        if status_value in alert_status_counts:
            alert_status_counts[status_value] += 1

    alert_review_summary = {
        "total_alerts": len(alerts),
        "status_counts": alert_status_counts,
        "interpretation": (
            "These are human review workflow statuses. "
            "A confirmed status means a reviewer confirmed the alert "
            "record. It does not independently prove a real-world "
            "security incident."
        ),
    }

    context = {
        "video": safe_dump(video),
        "total_frames_available": total_frames,
        "frames": [safe_dump(item) for item in frames],
        "vision_analyses": [
            safe_dump(item) for item in vision_results
        ],
        "security_alerts": [
            safe_dump(item) for item in alerts
        ],
        "alert_review_summary": alert_review_summary,
        "security_events": [
            safe_dump(item) for item in events
        ],
        "telemetry": [
            safe_dump(item) for item in telemetry
        ],
    }

    service = VideoQAService(settings)

    try:
        result = service.answer_question(
            question=request.question,
            context=context,
        )

    except VideoQAConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except VideoQAError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return {
        "video_id": video_id,
        "question": request.question,
        "answer": result["answer"],
        "model": result["model"],
        "evidence_summary": {
            "frames_available": total_frames,
            "frames_included": len(frames),
            "vision_analyses": len(vision_results),
            "security_alerts": len(alerts),
            "alert_review_summary": alert_review_summary,
            "security_events": len(events),
            "telemetry_records": len(telemetry),
        },
        "storage_modes": {
            "video": video_mode.value,
            "frames": frame_mode.value,
            "vision": vision_mode.value,
            "alerts": alert_mode.value,
            "events": event_mode.value,
            "telemetry": telemetry_mode.value,
        },
    }