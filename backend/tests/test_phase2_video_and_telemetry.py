"""Phase 2 tests for OpenCV video processing, motion scoring, telemetry, fallback DB, and API."""

from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np

from app.config import Settings
from app.db import DroneSecurityRepository
from app.main import create_app
from app.models import (
    SamplingStrategy,
    StorageMode,
    TelemetrySourceType,
)
from app.services import VideoProcessorService


def _create_synthetic_motion_video(
    output_path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    total_frames: int = 40,
) -> Path:
    """Create a real MP4 video: static dark scene first half, moving bright box second half."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    assert writer.isOpened(), "OpenCV VideoWriter failed to open test mp4 file"

    try:
        for idx in range(total_frames):
            frame = np.full((height, width, 3), 25, dtype=np.uint8)
            if idx >= total_frames // 2:
                x_pos = 20 + ((idx - total_frames // 2) * 12) % (width - 100)
                cv2.rectangle(frame, (x_pos, 60), (x_pos + 80, 180), (240, 240, 240), -1)
            writer.write(frame)
    finally:
        writer.release()
    return output_path


def _build_test_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "app_env": "test",
        "upload_dir": tmp_path / "uploads",
        "frames_dir": tmp_path / "frames",
        "frame_sample_seconds": 1.0,
        "max_frames_per_video": 10,
        "motion_delta_threshold": 8.0,
        "mongodb_uri": "mongodb://127.0.0.1:27999",  # Unreachable port for fallback testing
        "mongodb_timeout_ms": 300,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_video_metadata_fixed_and_motion_sampling(tmp_path: Path) -> None:
    settings = _build_test_settings(tmp_path, max_frames_per_video=3)
    processor = VideoProcessorService(settings)

    video_path = _create_synthetic_motion_video(tmp_path / "motion_test.mp4")
    meta = processor.inspect_video(video_path)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.native_fps == 10.0
    assert meta.raw_frame_count == 40
    assert meta.duration_sec == 4.0

    # Fixed-interval sampling capped at max_frames_per_video=3
    fixed_res = processor.process_video(
        video_id="vid_fixed",
        video_path=video_path,
        sampling_strategy=SamplingStrategy.FIXED_INTERVAL,
        sample_interval_sec=1.0,
    )
    assert len(fixed_res.frames) == 3
    assert [f.timestamp_sec for f in fixed_res.frames] == [0.0, 1.0, 2.0]
    assert fixed_res.frames[0].motion_score == 0.0
    assert fixed_res.frames[1].motion_score == 0.0
    assert fixed_res.frames[2].motion_score > 8.0
    assert fixed_res.frames[2].is_motion_significant is True
    assert Path(fixed_res.frames[0].image_path).exists()

    # Motion-based sampling skips static t=1.0 and captures change points
    motion_res = processor.process_video(
        video_id="vid_motion",
        video_path=video_path,
        sampling_strategy=SamplingStrategy.MOTION_BASED,
        max_frames=5,
        motion_threshold=8.0,
    )
    assert len(motion_res.frames) >= 2
    assert motion_res.frames[0].timestamp_sec == 0.0
    assert all(f.is_motion_significant for f in motion_res.frames[1:])


def test_repository_in_memory_fallback_reports_honestly(tmp_path: Path) -> None:
    settings = _build_test_settings(tmp_path)
    repo = DroneSecurityRepository(settings=settings)
    mode, connected, err = repo.check_health()
    assert mode == StorageMode.IN_MEMORY_FALLBACK
    assert connected is False
    assert err is not None


def test_repository_mid_operation_pymongo_error_falls_back(tmp_path: Path) -> None:
    from pymongo.errors import PyMongoError
    from app.models import TelemetryRecord

    settings = _build_test_settings(tmp_path)
    repo = DroneSecurityRepository(settings=settings, force_fallback=False)

    # Simulate an active MongoDB database handle that suddenly raises PyMongoError on write
    class BrokenCollection:
        def insert_many(self, docs):
            raise PyMongoError("Simulated mid-operation socket drop")

    class BrokenDB:
        def __getitem__(self, name: str):
            return BrokenCollection()

    repo._force_fallback = False
    repo._db = BrokenDB()  # type: ignore[assignment]

    rec = TelemetryRecord(
        drone_id="drone-mid-fail",
        timestamp_sec=1.0,
        clock_time="12:00:01",
        source_type=TelemetrySourceType.SIMULATED,
    )
    saved, used_mode = repo.save_telemetry_many([rec])
    assert len(saved) == 1
    assert used_mode == StorageMode.IN_MEMORY_FALLBACK

    listed, list_mode = repo.list_telemetry(drone_id="drone-mid-fail")
    assert list_mode == StorageMode.IN_MEMORY_FALLBACK
    assert len(listed) == 1


def test_avi_format_oversize_and_time_filter(tmp_path: Path) -> None:
    settings = _build_test_settings(tmp_path, max_upload_mb=1)
    app = create_app(settings_override=settings, force_memory_fallback=True)

    # Create a real AVI (MJPG) video clip
    avi_path = tmp_path / "gate_avi.avi"
    writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (160, 120))
    assert writer.isOpened()
    try:
        for idx in range(15):
            frame = np.full((120, 160, 3), 30 if idx < 8 else 200, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    with TestClient(app) as client:
        # Oversized upload check (> 1 MB)
        oversized = client.post(
            "/api/videos/upload",
            files={"file": ("too_big.mp4", b"0" * (1024 * 1024 + 100), "video/mp4")},
        )
        assert oversized.status_code == 400

        # Upload real AVI clip
        with avi_path.open("rb") as fh:
            res = client.post(
                "/api/videos/upload",
                files={"file": ("gate_avi.avi", fh, "video/x-msvideo")},
                data={"sample_interval_sec": "1.0", "max_frames": "5"},
            )
        assert res.status_code == 201
        vid_id = res.json()["video"]["video_id"]
        assert res.json()["video"]["width"] == 160
        assert res.json()["video"]["height"] == 120
        assert res.json()["video"]["duration_sec"] == 3.0

        # Time-range filter check
        filtered = client.get(f"/api/videos/{vid_id}/frames?start_sec=1.0&end_sec=2.0")
        assert filtered.status_code == 200
        assert all(1.0 <= f["timestamp_sec"] <= 2.0 for f in filtered.json()["frames"])

        # Invalid time range check
        bad_range = client.get(f"/api/videos/{vid_id}/frames?start_sec=2.0&end_sec=1.0")
        assert bad_range.status_code == 422


def test_api_endpoints_in_fallback_mode(tmp_path: Path) -> None:
    settings = _build_test_settings(tmp_path, max_upload_mb=5)
    app = create_app(settings_override=settings, force_memory_fallback=True)
    video_path = _create_synthetic_motion_video(tmp_path / "gate_patrol.mp4")

    with TestClient(app) as client:
        # 1. Health reports degraded + in_memory_fallback
        health = client.get("/api/health")
        assert health.status_code == 200
        health_data = health.json()
        assert health_data["status"] == "degraded"
        assert health_data["storage_mode"] == "in_memory_fallback"
        assert health_data["mongodb_connected"] is False

        # 2. Invalid upload validations
        bad_ext = client.post(
            "/api/videos/upload",
            files={"file": ("notes.txt", b"not a video", "text/plain")},
        )
        assert bad_ext.status_code == 400

        empty_vid = client.post(
            "/api/videos/upload",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert empty_vid.status_code == 400

        corrupt_vid = client.post(
            "/api/videos/upload",
            files={"file": ("corrupt.mp4", b"corrupted-bytes-12345", "video/mp4")},
        )
        assert corrupt_vid.status_code == 400

        # 3. Valid video upload with simulated telemetry
        with video_path.open("rb") as fh:
            upload_res = client.post(
                "/api/videos/upload",
                files={"file": ("gate_patrol.mp4", fh, "video/mp4")},
                data={
                    "sampling_strategy": "fixed_interval",
                    "sample_interval_sec": "1.0",
                    "max_frames": "4",
                    "drone_id": "sim-drone-99",
                    "zone": "main_gate",
                    "start_clock_time": "00:01:00",
                    "telemetry_profile": "midnight_gate_patrol",
                },
            )
        assert upload_res.status_code == 201
        upload_json = upload_res.json()
        video_id = upload_json["video"]["video_id"]
        assert upload_json["storage_mode"] == "in_memory_fallback"
        assert upload_json["persisted_to"] == "in_memory_fallback"
        assert upload_json["video"]["telemetry_source"] == "simulated"
        assert upload_json["video"]["telemetry_is_simulated"] is True
        assert upload_json["video"]["width"] == 320
        assert upload_json["video"]["height"] == 240
        assert len(upload_json["frames"]) == 4

        # 4. List videos
        videos_res = client.get("/api/videos")
        assert videos_res.status_code == 200
        assert videos_res.json()["total"] == 1

        # 5. Retrieve frames with filters + 404 check
        frames_res = client.get(f"/api/videos/{video_id}/frames?only_motion_significant=true")
        assert frames_res.status_code == 200
        assert frames_res.json()["total_matches"] >= 1
        assert all(f["is_motion_significant"] for f in frames_res.json()["frames"])

        missing_res = client.get("/api/videos/vid_missing/frames")
        assert missing_res.status_code == 404

        # 6. Telemetry validation: reject mislabeled real vs simulated and out-of-range fields
        mislabeled = client.post(
            "/api/telemetry",
            json={
                "drone_id": "drone-01",
                "timestamp_sec": 1.0,
                "clock_time": "12:00:01",
                "latitude": 37.77,
                "longitude": -122.41,
                "altitude_m": 20.0,
                "speed_mps": 3.0,
                "heading_deg": 90.0,
                "battery_pct": 88.0,
                "flight_mode": "AUTO",
                "source_type": "real_uploaded",
                "is_simulated": True,
            },
        )
        assert mislabeled.status_code == 422

        bad_battery = client.post(
            "/api/telemetry",
            json={
                "drone_id": "drone-01",
                "timestamp_sec": 1.0,
                "clock_time": "12:00:01",
                "latitude": 37.77,
                "longitude": -122.41,
                "altitude_m": 20.0,
                "speed_mps": 3.0,
                "heading_deg": 90.0,
                "battery_pct": 140.0,
                "flight_mode": "AUTO",
                "source_type": "real_uploaded",
            },
        )
        assert bad_battery.status_code == 422

        # 7. Valid real telemetry ingest + retrieval
        real_tel = client.post(
            "/api/telemetry",
            json={
                "video_id": video_id,
                "drone_id": "flyt-real-01",
                "timestamp_sec": 2.5,
                "clock_time": "12:00:02",
                "zone": "garage",
                "latitude": 37.775,
                "longitude": -122.419,
                "altitude_m": 15.0,
                "speed_mps": 4.2,
                "heading_deg": 180.0,
                "battery_pct": 84.5,
                "flight_mode": "GUIDED",
                "source_type": "real_uploaded",
                "is_simulated": False,
            },
        )
        assert real_tel.status_code == 201
        assert real_tel.json()["telemetry"][0]["is_simulated"] is False

        tel_real_filter = client.get("/api/telemetry?is_simulated=false")
        assert tel_real_filter.status_code == 200
        assert tel_real_filter.json()["total"] == 1
        assert tel_real_filter.json()["telemetry"][0]["drone_id"] == "flyt-real-01"

        # 8. Events endpoint returns ingestion + motion events
        events_res = client.get(f"/api/events?video_id={video_id}")
        assert events_res.status_code == 200
        events_data = events_res.json()
        assert events_data["total"] >= 2
        event_types = {ev["event_type"] for ev in events_data["events"]}
        assert "video_ingested" in event_types
        assert "significant_motion_detected" in event_types
