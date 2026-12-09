"""Phase 3 tests for Gemini Vision frame analysis, error handling, MongoDB persistence, and API."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
import numpy as np
import pytest
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from app.config import Settings, get_settings
from app.db import DroneSecurityRepository
from app.main import create_app
from app.models import (
    AlertSeverity,
    ConfidenceLevel,
    DetectedObject,
    FrameRecord,
    SecurityObservation,
    StorageMode,
    TelemetryRecord,
    TelemetrySourceType,
    VideoAnalysisRecord,
    VideoProcessingStatus,
    VisionAnalysisStatus,
    VisionFrameAnalysis,
)
from app.services import GeminiVisionService


def _create_surveillance_test_video(output_path: Path) -> Path:
    """Create a synthetic MP4 scene with distinct road, gate, vehicle, and person shapes."""
    width, height = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, 5.0, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(10):
            frame = np.full((height, width, 3), (60, 95, 60), dtype=np.uint8)  # Green ground
            # Road & gate area
            cv2.rectangle(frame, (0, 180), (640, 360), (70, 70, 75), -1)
            cv2.rectangle(frame, (40, 90), (220, 180), (160, 160, 170), 4)  # Gate bars
            # Blue truck-like vehicle moving slightly across frames
            x_shift = idx * 8
            cv2.rectangle(frame, (260 + x_shift, 195), (430 + x_shift, 275), (190, 80, 30), -1)
            cv2.rectangle(frame, (370 + x_shift, 170), (430 + x_shift, 200), (210, 110, 50), -1)
            cv2.circle(frame, (295 + x_shift, 280), 16, (25, 25, 25), -1)
            cv2.circle(frame, (400 + x_shift, 280), 16, (25, 25, 25), -1)
            # Person silhouette near gate
            cv2.circle(frame, (130, 155), 10, (220, 200, 180), -1)
            cv2.rectangle(frame, (122, 166), (138, 210), (40, 40, 180), -1)
            writer.write(frame)
    finally:
        writer.release()
    return output_path


def _make_frame_record(tmp_path: Path, frame_id: str = "frm_unit_1", ts: float = 2.0) -> FrameRecord:
    img = np.full((120, 160, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (110, 90), (200, 60, 20), -1)
    img_path = tmp_path / f"{frame_id}.jpg"
    cv2.imwrite(str(img_path), img)
    return FrameRecord(
        frame_id=frame_id,
        video_id="vid_unit_1",
        frame_index=1,
        timestamp_sec=ts,
        formatted_offset="00:00:02.000",
        motion_score=14.2,
        is_motion_significant=True,
        image_path=str(img_path),
        telemetry=TelemetryRecord(
            video_id="vid_unit_1",
            drone_id="sim-drone-01",
            timestamp_sec=ts,
            clock_time="00:01:02",
            zone="main_gate",
            altitude_m=18.0,
            source_type=TelemetrySourceType.SIMULATED,
            is_simulated=True,
            simulation_profile="midnight_gate_patrol",
        ),
    )


def _unit_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "app_env": "test",
        "gemini_api_key": "AIzaFakeTestKeyForMockedUnitTestsOnly123456",
        "gemini_model": "gemini-2.5-flash",
        "gemini_timeout_seconds": 15,
        "gemini_max_retries": 2,
        "upload_dir": tmp_path / "uploads",
        "frames_dir": tmp_path / "frames",
        "max_frames_per_video": 5,
        "mongodb_uri": "mongodb://127.0.0.1:27999",
        "mongodb_timeout_ms": 300,
    }
    defaults.update(overrides)
    return Settings(**defaults)


class _FakeModelsAPI:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeGenAIClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.models = _FakeModelsAPI(outcomes)


def test_gemini_client_config_and_secret_safety(tmp_path: Path) -> None:
    settings = _unit_settings(tmp_path)
    service = GeminiVisionService(settings=settings)
    assert service.is_configured() is True
    assert service.model_name == "gemini-2.5-flash"

    # Verify lazy client creation configures HttpOptions timeout in ms and masks secrets in errors
    client = service._get_client()
    assert client is not None
    sanitized = service._sanitize_error_message(
        RuntimeError("Failure with AIzaSySecretKeyShouldNeverAppear1234567890")
    )
    assert "AIzaSySecretKeyShouldNeverAppear" not in sanitized
    assert "[REDACTED_SECRET]" in sanitized

    # Unconfigured key fails cleanly without fabricating detections
    no_key_settings = _unit_settings(tmp_path, gemini_api_key=None)
    no_key_service = GeminiVisionService(settings=no_key_settings)
    assert no_key_service.is_configured() is False
    frame = _make_frame_record(tmp_path)
    res = no_key_service.analyze_frame(frame)
    assert res.analysis_status == VisionAnalysisStatus.FAILED
    assert res.confidence == ConfidenceLevel.UNCERTAIN
    assert res.detected_objects == []
    assert "not configured" in (res.error_message or "")


def test_pydantic_vision_validation_and_fenced_json_parsing(tmp_path: Path) -> None:
    frame = _make_frame_record(tmp_path, frame_id="frm_ts_99", ts=12.5)
    fenced_json = """```json
    {
      "scene_description": "A blue truck is visible near the main gate at night.",
      "detected_objects": [
        {
          "label": "Truck",
          "description": "Blue pickup truck",
          "confidence": "high",
          "bounding_box": [120, 240, 480, 620]
        },
        {
          "label": "Person",
          "confidence": "low",
          "bounding_box": null
        }
      ],
      "detected_activities": ["Vehicle stopped near main gate"],
      "security_observations": [
        {
          "observation": "Person near main gate during late-night hours",
          "severity": "medium",
          "evidence": "Person silhouette adjacent to gate at 00:01:02",
          "confidence": "low"
        }
      ],
      "visibility_conditions": "low-light night",
      "confidence": "medium",
      "uncertainty_notes": ["Low lighting prevents reading license plate."]
    }
    ```"""
    fake_client = _FakeGenAIClient([SimpleNamespace(text=fenced_json)])
    service = GeminiVisionService(settings=_unit_settings(tmp_path), client=fake_client)

    analysis = service.analyze_frame(frame, analysis_version="v1")
    assert analysis.analysis_status == VisionAnalysisStatus.SUCCESS
    assert analysis.frame_id == "frm_ts_99"
    assert analysis.video_id == "vid_unit_1"
    assert analysis.timestamp_sec == 12.5
    assert analysis.model_name == "gemini-2.5-flash"
    assert analysis.detected_objects[0].label == "truck"
    assert analysis.detected_objects[0].bounding_box == [120.0, 240.0, 480.0, 620.0]
    assert analysis.detected_objects[1].bounding_box is None
    assert len(analysis.security_observations) == 1
    assert analysis.security_observations[0].severity == AlertSeverity.MEDIUM
    assert analysis.uncertainty_notes == ["Low lighting prevents reading license plate."]


def test_malformed_gemini_responses_handled_safely(tmp_path: Path) -> None:
    frame = _make_frame_record(tmp_path)
    settings = _unit_settings(tmp_path)

    for bad_payload in [
        SimpleNamespace(text="{not valid json"),
        SimpleNamespace(text=""),
        SimpleNamespace(text=json.dumps({"detected_objects": []})),  # Missing scene_description
        SimpleNamespace(text=json.dumps(["unexpected", "array"])),
    ]:
        client = _FakeGenAIClient([bad_payload])
        service = GeminiVisionService(settings=settings, client=client)
        result = service.analyze_frame(frame)
        assert result.analysis_status == VisionAnalysisStatus.FAILED
        assert result.confidence == ConfidenceLevel.UNCERTAIN
        assert result.detected_objects == []
        assert result.error_message is not None


def test_timeout_retry_and_auth_failure_handling(tmp_path: Path) -> None:
    frame = _make_frame_record(tmp_path)
    sleeps: list[float] = []

    # 1. Transient timeout then success on 2nd retry
    valid_json = json.dumps(
        {
            "scene_description": "Clear perimeter roadway.",
            "detected_objects": [],
            "detected_activities": ["No vehicle movement"],
            "security_observations": [],
            "visibility_conditions": "daylight",
            "confidence": "high",
            "uncertainty_notes": [],
        }
    )
    retry_client = _FakeGenAIClient(
        [
            TimeoutError("Request timed out"),
            genai_errors.ServerError(503, {"error": {"message": "Unavailable"}}, None),
            SimpleNamespace(text=valid_json),
        ]
    )
    retry_service = GeminiVisionService(
        settings=_unit_settings(tmp_path, gemini_max_retries=2),
        client=retry_client,
        sleep_fn=sleeps.append,
    )
    res_ok = retry_service.analyze_frame(frame)
    assert res_ok.analysis_status == VisionAnalysisStatus.SUCCESS
    assert len(retry_client.models.calls) == 3
    assert sleeps == [1.0, 2.0]

    # 2. Non-retryable 401 auth error stops on first attempt
    auth_client = _FakeGenAIClient(
        [genai_errors.ClientError(401, {"error": {"message": "API key invalid"}}, None)]
    )
    auth_service = GeminiVisionService(
        settings=_unit_settings(tmp_path, gemini_max_retries=2),
        client=auth_client,
        sleep_fn=sleeps.append,
    )
    res_auth = auth_service.analyze_frame(frame)
    assert res_auth.analysis_status == VisionAnalysisStatus.FAILED
    assert len(auth_client.models.calls) == 1
    assert "401" in (res_auth.error_message or "")

    # 3. 404 model-unavailable triggers fallback model cleanly
    fallback_client = _FakeGenAIClient(
        [
            genai_errors.ClientError(
                404,
                {"error": {"message": "This model models/gemini-2.5-flash is no longer available to new users."}},
                None,
            ),
            SimpleNamespace(text=valid_json),
        ]
    )
    fallback_service = GeminiVisionService(
        settings=_unit_settings(tmp_path),
        client=fallback_client,
        sleep_fn=sleeps.append,
    )
    res_fb = fallback_service.analyze_frame(frame)
    assert res_fb.analysis_status == VisionAnalysisStatus.SUCCESS
    assert res_fb.model_name == "gemini-3.5-flash-lite"
    assert fallback_client.models.calls[0]["model"] == "gemini-2.5-flash"
    assert fallback_client.models.calls[1]["model"] == "gemini-3.5-flash-lite"
    assert any("Fallback model" in note for note in res_fb.uncertainty_notes)


def test_vision_api_endpoints_and_timestamp_association(tmp_path: Path) -> None:
    video_path = _create_surveillance_test_video(tmp_path / "gate_scene.mp4")
    fake_payload = json.dumps(
        {
            "scene_description": "Blue truck near main gate with one pedestrian nearby.",
            "detected_objects": [
                {"label": "truck", "confidence": "high", "bounding_box": [180, 250, 280, 440]},
                {"label": "person", "confidence": "medium", "bounding_box": None},
            ],
            "detected_activities": ["Truck passing main gate"],
            "security_observations": [
                {
                    "observation": "Vehicle activity at main gate",
                    "severity": "low",
                    "evidence": "Blue truck visible near gate barrier",
                    "confidence": "high",
                }
            ],
            "visibility_conditions": "daylight",
            "confidence": "high",
            "uncertainty_notes": [],
        }
    )
    fake_client = _FakeGenAIClient(
        [SimpleNamespace(text=fake_payload), SimpleNamespace(text=fake_payload)]
    )
    settings = _unit_settings(tmp_path, frame_sample_seconds=1.0, max_frames_per_video=2)
    vision_svc = GeminiVisionService(settings=settings, client=fake_client)
    app = create_app(
        settings_override=settings,
        force_memory_fallback=True,
        vision_service_override=vision_svc,
    )

    with TestClient(app) as client:
        with video_path.open("rb") as fh:
            up = client.post(
                "/api/videos/upload",
                files={"file": ("gate_scene.mp4", fh, "video/mp4")},
                data={"sample_interval_sec": "1.0", "max_frames": "2"},
            )
        assert up.status_code == 201
        vid_id = up.json()["video"]["video_id"]
        uploaded_frames = up.json()["frames"]
        assert len(uploaded_frames) == 2

        # Analyze frames via POST endpoint
        analyze_res = client.post(
            f"/api/videos/{vid_id}/analyze-frames",
            json={"max_frames": 2, "analysis_version": "v1"},
        )
        assert analyze_res.status_code == 200
        body = analyze_res.json()
        assert body["requested_frames"] == 2
        assert body["succeeded_count"] == 2
        assert body["failed_count"] == 0
        assert body["skipped_count"] == 0
        assert body["results"][0]["frame_id"] == uploaded_frames[0]["frame_id"]
        assert body["results"][0]["timestamp_sec"] == uploaded_frames[0]["timestamp_sec"]
        assert body["results"][1]["timestamp_sec"] == uploaded_frames[1]["timestamp_sec"]

        # Re-running without overwrite_existing skips already-analyzed frames cleanly
        re_run = client.post(
            f"/api/videos/{vid_id}/analyze-frames",
            json={"max_frames": 2, "analysis_version": "v1", "overwrite_existing": False},
        )
        assert re_run.status_code == 200
        assert re_run.json()["skipped_count"] == 2
        assert re_run.json()["analyzed_count"] == 0

        # Retrieve via GET vision-results
        get_res = client.get(f"/api/videos/{vid_id}/vision-results")
        assert get_res.status_code == 200
        assert get_res.json()["total"] == 2

        # Frame search by object_label now works via indexed_labels update!
        truck_frames = client.get(f"/api/videos/{vid_id}/frames?object_label=truck")
        assert truck_frames.status_code == 200
        assert truck_frames.json()["total_matches"] == 2

        # 404 on unknown video
        assert client.post("/api/videos/vid_missing/analyze-frames").status_code == 404
        assert client.get("/api/videos/vid_missing/vision-results").status_code == 404


def test_unconfigured_gemini_returns_503(tmp_path: Path) -> None:
    video_path = _create_surveillance_test_video(tmp_path / "gate_503.mp4")
    settings = _unit_settings(tmp_path, gemini_api_key=None)
    app = create_app(settings_override=settings, force_memory_fallback=True)
    with TestClient(app) as client:
        with video_path.open("rb") as fh:
            up = client.post(
                "/api/videos/upload",
                files={"file": ("gate_503.mp4", fh, "video/mp4")},
                data={"max_frames": "1"},
            )
        vid_id = up.json()["video"]["video_id"]
        res = client.post(f"/api/videos/{vid_id}/analyze-frames")
        assert res.status_code == 503


def test_live_mongodb_vision_persistence_and_deduplication(tmp_path: Path) -> None:
    settings = get_settings()
    try:
        probe = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=settings.mongodb_timeout_ms)
        probe.admin.command("ping")
        probe.close()
    except PyMongoError as exc:
        pytest.fail(f"Local MongoDB not reachable: {exc}")

    repo = DroneSecurityRepository(settings=settings)
    vid_id = "vid_mongo_vision_test"
    frm_id = "frm_mongo_vision_1"
    try:
        video = VideoAnalysisRecord(
            video_id=vid_id,
            filename="mongo_vis.mp4",
            telemetry_source=TelemetrySourceType.SIMULATED,
            telemetry_is_simulated=True,
            status=VideoProcessingStatus.COMPLETED,
        )
        repo.save_video(video)
        frame = _make_frame_record(tmp_path, frame_id=frm_id, ts=3.0)
        frame.video_id = vid_id
        repo.save_frames([frame])

        first = VisionFrameAnalysis(
            frame_id=frm_id,
            video_id=vid_id,
            timestamp_sec=3.0,
            scene_description="Initial analysis",
            detected_objects=[DetectedObject(label="car", confidence=ConfidenceLevel.MEDIUM)],
            detected_activities=["Car parked"],
            security_observations=[
                SecurityObservation(
                    observation="Parked vehicle",
                    severity=AlertSeverity.LOW,
                    evidence="Car visible in frame",
                    confidence=ConfidenceLevel.MEDIUM,
                )
            ],
            confidence=ConfidenceLevel.MEDIUM,
            model_name="gemini-2.5-flash",
            analysis_version="v1",
            analysis_status=VisionAnalysisStatus.SUCCESS,
        )
        updated = first.model_copy(
            update={
                "scene_description": "Updated analysis for same frame+version",
                "detected_objects": [DetectedObject(label="truck", confidence=ConfidenceLevel.HIGH)],
            }
        )

        _, mode1 = repo.save_vision_analyses([first])
        _, mode2 = repo.save_vision_analyses([updated])
        assert mode1 == StorageMode.MONGODB
        assert mode2 == StorageMode.MONGODB

        listed, list_mode = repo.list_vision_analyses(video_id=vid_id)
        assert list_mode == StorageMode.MONGODB
        assert len(listed) == 1  # Deduplicated on (frame_id, analysis_version)
        assert listed[0].scene_description == "Updated analysis for same frame+version"

        matched_frames, total_matches, _ = repo.get_frames_by_video(
            video_id=vid_id, object_label="truck"
        )
        assert total_matches == 1
        assert matched_frames[0].frame_id == frm_id
    finally:
        repo.close()
        client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=settings.mongodb_timeout_ms)
        db = client[settings.mongodb_db_name]
        db["videos"].delete_many({"video_id": vid_id})
        db["extracted_frames"].delete_many({"video_id": vid_id})
        db["vision_analyses"].delete_many({"video_id": vid_id})
        client.close()


def test_real_gemini_vision_api_on_extracted_video_frame(tmp_path: Path) -> None:
    """Real end-to-end test: extract JPEG from video, analyze with live Gemini API, persist in MongoDB."""
    settings = get_settings()
    if not settings.is_gemini_configured:
        pytest.fail("GEMINI_API_KEY must be configured in .env for the real Gemini Vision test.")

    test_settings = settings.model_copy(
        update={
            "upload_dir": tmp_path / "uploads",
            "frames_dir": tmp_path / "frames",
            "max_frames_per_video": 1,
        }
    )
    app = create_app(settings_override=test_settings, force_memory_fallback=False)
    video_path = _create_surveillance_test_video(tmp_path / "real_gemini_clip.mp4")
    created_video_id: str | None = None

    try:
        with TestClient(app) as client:
            with video_path.open("rb") as fh:
                up = client.post(
                    "/api/videos/upload",
                    files={"file": ("real_gemini_clip.mp4", fh, "video/mp4")},
                    data={
                        "sample_interval_sec": "1.0",
                        "max_frames": "1",
                        "zone": "main_gate",
                        "start_clock_time": "12:00:00",
                    },
                )
            assert up.status_code == 201
            created_video_id = up.json()["video"]["video_id"]
            frame_id = up.json()["frames"][0]["frame_id"]

            analyze_res = client.post(
                f"/api/videos/{created_video_id}/analyze-frames",
                json={"max_frames": 1, "analysis_version": "v1_real_test"},
            )
            assert analyze_res.status_code == 200
            payload = analyze_res.json()
            assert payload["succeeded_count"] == 1
            assert payload["failed_count"] == 0
            assert payload["persisted_to"] == "mongodb"

            item = payload["results"][0]
            assert payload["model_name"] == item["model_name"]
            assert item["frame_id"] == frame_id
            assert item["video_id"] == created_video_id
            assert item["analysis_status"] == "success"
            assert len(item["scene_description"]) > 10

            # Print real structured response (contains zero secrets) for verification audit
            print("\nREAL_GEMINI_VISION_SAMPLE_OUTPUT:", json.dumps(item, indent=2))

            stored_res = client.get(f"/api/videos/{created_video_id}/vision-results")
            assert stored_res.status_code == 200
            assert stored_res.json()["total"] == 1
    finally:
        if created_video_id:
            client = MongoClient(
                settings.mongodb_uri, serverSelectionTimeoutMS=settings.mongodb_timeout_ms
            )
            db = client[settings.mongodb_db_name]
            db["videos"].delete_many({"video_id": created_video_id})
            db["extracted_frames"].delete_many({"video_id": created_video_id})
            db["telemetry"].delete_many({"video_id": created_video_id})
            db["security_events"].delete_many({"video_id": created_video_id})
            db["vision_analyses"].delete_many({"video_id": created_video_id})
            client.close()
