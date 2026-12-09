"""Phase 2 live MongoDB integration tests against local MongoDB server."""

import json
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from app.config import get_settings
from app.db import DroneSecurityRepository
from app.main import create_app
from app.models import (
    AlertSeverity,
    SecurityEventRecord,
    StorageMode,
    TelemetryRecord,
    TelemetrySourceType,
    VideoAnalysisRecord,
    VideoProcessingStatus,
)


def _ensure_local_mongo_reachable() -> None:
    settings = get_settings()
    try:
        client = MongoClient(
            settings.mongodb_uri,
            serverSelectionTimeoutMS=settings.mongodb_timeout_ms,
        )
        client.admin.command("ping")
        client.close()
    except PyMongoError as exc:
        pytest.fail(f"Local MongoDB not reachable for live test: {exc}")


def _cleanup_mongo_records(video_ids: list[str], drone_ids: list[str]) -> None:
    settings = get_settings()
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=settings.mongodb_timeout_ms)
    try:
        db = client[settings.mongodb_db_name]
        if video_ids:
            db["videos"].delete_many({"video_id": {"$in": video_ids}})
            db["extracted_frames"].delete_many({"video_id": {"$in": video_ids}})
            db["telemetry"].delete_many({"video_id": {"$in": video_ids}})
            db["security_events"].delete_many({"video_id": {"$in": video_ids}})
        if drone_ids:
            db["telemetry"].delete_many({"drone_id": {"$in": drone_ids}})
    finally:
        client.close()


def _create_sample_video(output_path: Path) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, 10.0, (320, 240))
    assert writer.isOpened()
    try:
        for idx in range(30):
            frame = np.full((240, 320, 3), 20, dtype=np.uint8)
            if idx >= 15:
                cv2.rectangle(frame, (80, 60), (220, 180), (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()
    return output_path


def test_live_mongodb_insert_and_read_roundtrip() -> None:
    _ensure_local_mongo_reachable()
    settings = get_settings()
    repo = DroneSecurityRepository(settings=settings)
    test_video_id = "vid_mongo_roundtrip_test"
    test_drone_id = "drone_mongo_test_01"

    try:
        mode, connected, err = repo.check_health()
        assert mode == StorageMode.MONGODB
        assert connected is True
        assert err is None

        video = VideoAnalysisRecord(
            video_id=test_video_id,
            filename="mongo_test.mp4",
            width=320,
            height=240,
            duration_sec=3.0,
            native_fps=10.0,
            raw_frame_count=30,
            telemetry_source=TelemetrySourceType.REAL_UPLOADED,
            telemetry_is_simulated=False,
            status=VideoProcessingStatus.COMPLETED,
        )
        saved_vid, save_mode = repo.save_video(video)
        assert save_mode == StorageMode.MONGODB
        assert saved_vid.storage_mode == StorageMode.MONGODB

        fetched_vid, read_mode = repo.get_video(test_video_id)
        assert read_mode == StorageMode.MONGODB
        assert fetched_vid is not None
        assert fetched_vid.filename == "mongo_test.mp4"

        tel = TelemetryRecord(
            video_id=test_video_id,
            drone_id=test_drone_id,
            timestamp_sec=1.5,
            clock_time="12:00:01",
            zone="main_gate",
            latitude=37.775,
            longitude=-122.419,
            altitude_m=22.0,
            speed_mps=4.0,
            heading_deg=45.0,
            battery_pct=91.0,
            flight_mode="GUIDED",
            source_type=TelemetrySourceType.REAL_UPLOADED,
        )
        saved_tels, tel_mode = repo.save_telemetry_many([tel])
        assert tel_mode == StorageMode.MONGODB
        assert len(saved_tels) == 1

        event = SecurityEventRecord(
            video_id=test_video_id,
            event_type="mongodb_verification",
            severity=AlertSeverity.LOW,
            title="MongoDB verification event",
            description="Verified real MongoDB write and read.",
            telemetry_source=TelemetrySourceType.REAL_UPLOADED,
            telemetry_is_simulated=False,
        )
        saved_evts, evt_mode = repo.save_security_events([event])
        assert evt_mode == StorageMode.MONGODB
        assert len(saved_evts) == 1
    finally:
        repo.close()
        _cleanup_mongo_records([test_video_id], [test_drone_id])


def test_live_fastapi_endpoints_with_mongodb(tmp_path: Path) -> None:
    _ensure_local_mongo_reachable()
    settings = get_settings().model_copy(
        update={
            "upload_dir": tmp_path / "uploads",
            "frames_dir": tmp_path / "frames",
            "frame_sample_seconds": 1.0,
            "max_frames_per_video": 5,
            "motion_delta_threshold": 8.0,
        }
    )
    app = create_app(settings_override=settings, force_memory_fallback=False)
    video_path = _create_sample_video(tmp_path / "live_mongo_clip.mp4")
    created_video_ids: list[str] = []
    created_drone_ids = ["real-drone-mongo-test"]

    try:
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["storage_mode"] == "mongodb"
            assert health.json()["mongodb_connected"] is True

            real_telemetry_payload = [
                {
                    "drone_id": "real-drone-mongo-test",
                    "timestamp_sec": 0.0,
                    "clock_time": "14:15:00",
                    "zone": "main_gate",
                    "latitude": 37.7751,
                    "longitude": -122.4192,
                    "altitude_m": 20.0,
                    "speed_mps": 2.5,
                    "heading_deg": 90.0,
                    "battery_pct": 95.0,
                    "flight_mode": "LOITER",
                    "source_type": "real_uploaded",
                    "is_simulated": False,
                },
                {
                    "drone_id": "real-drone-mongo-test",
                    "timestamp_sec": 2.0,
                    "clock_time": "14:15:02",
                    "zone": "garage",
                    "latitude": 37.7754,
                    "longitude": -122.4195,
                    "altitude_m": 21.0,
                    "speed_mps": 3.1,
                    "heading_deg": 110.0,
                    "battery_pct": 94.2,
                    "flight_mode": "AUTO",
                    "source_type": "real_uploaded",
                    "is_simulated": False,
                },
            ]

            with video_path.open("rb") as fh:
                res = client.post(
                    "/api/videos/upload",
                    files={"file": ("live_mongo_clip.mp4", fh, "video/mp4")},
                    data={
                        "sampling_strategy": "fixed_interval",
                        "sample_interval_sec": "1.0",
                        "max_frames": "3",
                        "telemetry_json": json.dumps(real_telemetry_payload),
                    },
                )
            assert res.status_code == 201
            data = res.json()
            vid_id = data["video"]["video_id"]
            created_video_ids.append(vid_id)
            assert data["storage_mode"] == "mongodb"
            assert data["persisted_to"] == "mongodb"
            assert data["video"]["telemetry_source"] == "real_uploaded"
            assert data["video"]["telemetry_is_simulated"] is False
            assert len(data["frames"]) == 3

            frames_res = client.get(f"/api/videos/{vid_id}/frames")
            assert frames_res.status_code == 200
            assert frames_res.json()["storage_mode"] == "mongodb"
            assert frames_res.json()["total_matches"] == 3

            tel_res = client.get(f"/api/telemetry?video_id={vid_id}")
            assert tel_res.status_code == 200
            assert tel_res.json()["storage_mode"] == "mongodb"
            assert tel_res.json()["total"] == 3

            ev_res = client.get(f"/api/events?video_id={vid_id}")
            assert ev_res.status_code == 200
            assert ev_res.json()["storage_mode"] == "mongodb"
            assert ev_res.json()["total"] >= 2
    finally:
        _cleanup_mongo_records(created_video_ids, created_drone_ids)
