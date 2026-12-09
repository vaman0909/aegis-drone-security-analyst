
from typing import Any

from app.db import DroneSecurityRepository


def load_video_analysis_state(
    repository: DroneSecurityRepository,
    video_id: str,
) -> dict[str, Any]:
    """
    Load existing MongoDB records and prepare them
    as JSON-compatible input for the LangGraph workflow.
    """

    # 1. Retrieve video metadata
    video, video_storage = repository.get_video(video_id)

    if video is None:
        raise ValueError(f"Video not found: {video_id}")

    # 2. Retrieve extracted frames
    frames, total_frames, frame_storage = (
        repository.get_frames_by_video(
            video_id=video_id,
            limit=500,
            offset=0,
        )
    )

    # Exclude large image data such as base64 thumbnails.
    frame_data = []

    for frame in frames:
        frame_data.append({
            "frame_id": frame.frame_id,
            "video_id": frame.video_id,
            "frame_index": frame.frame_index,
            "timestamp_sec": frame.timestamp_sec,
            "formatted_offset": frame.formatted_offset,
            "motion_score": frame.motion_score,
            "is_motion_significant": frame.is_motion_significant,
            "indexed_labels": frame.indexed_labels,
        })

    # 3. Retrieve previously saved vision analyses.
    # This does not call Gemini again.
    vision_analyses, vision_storage = (
        repository.list_vision_analyses(
            video_id=video_id,
            limit=500,
        )
    )

    vision_data = [
        analysis.model_dump(mode="json")
        for analysis in vision_analyses
    ]

    # 4. Retrieve telemetry associated with this video.
    telemetry, telemetry_storage = (
        repository.list_telemetry(
            video_id=video_id,
            limit=500,
        )
    )

    telemetry_data = [
        record.model_dump(mode="json")
        for record in telemetry
    ]

    # 5. Return JSON-compatible LangGraph input.
    return {
        "video_id": video_id,
        "video_metadata": video.model_dump(mode="json"),
        "frames": frame_data,
        "vision_analyses": vision_data,
        "telemetry": telemetry_data,
        "errors": [],
        "storage_modes": {
            "video": video_storage.value,
            "frames": frame_storage.value,
            "vision": vision_storage.value,
            "telemetry": telemetry_storage.value,
        },
        "total_frames_available": total_frames,
    }
