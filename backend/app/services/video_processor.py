"""OpenCV video validation, metadata extraction, frame sampling, and motion scoring."""

import base64
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from app.config import Settings
from app.models import SamplingStrategy

logger = logging.getLogger("drone_security_analyst.video")

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class VideoValidationError(ValueError):
    """Raised when an uploaded video is unsupported, empty, oversized, or corrupted."""


@dataclass(slots=True)
class VideoMetadata:
    """Technical metadata extracted from a video stream via OpenCV."""

    width: int
    height: int
    native_fps: float
    raw_frame_count: int
    duration_sec: float


@dataclass(slots=True)
class ExtractedFrameData:
    """Raw extracted frame artifact and motion metrics prior to telemetry/vision enrichment."""

    frame_index: int
    raw_frame_number: int
    timestamp_sec: float
    formatted_offset: str
    sampling_strategy: SamplingStrategy
    motion_score: float
    is_motion_significant: bool
    image_path: str
    thumbnail_base64: str


@dataclass(slots=True)
class VideoExtractionResult:
    """Complete result from inspecting and extracting frames from a video file."""

    metadata: VideoMetadata
    frames: list[ExtractedFrameData]


def format_offset(seconds: float) -> str:
    """Format elapsed video seconds into HH:MM:SS.mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _prepare_gray_for_motion(frame_bgr: np.ndarray, target_width: int = 320) -> np.ndarray:
    """Downscale and blur grayscale frame for stable frame-to-frame motion scoring."""
    height, width = frame_bgr.shape[:2]
    if width > target_width:
        scale = target_width / float(width)
        resized = cv2.resize(
            frame_bgr,
            (target_width, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = frame_bgr
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def compute_motion_score(prev_gray: np.ndarray | None, curr_gray: np.ndarray) -> float:
    """Compute mean absolute pixel intensity delta between two prepared grayscale frames."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 0.0
    diff = cv2.absdiff(prev_gray, curr_gray)
    return round(float(np.mean(diff)), 3)


def _encode_thumbnail_base64(frame_bgr: np.ndarray, max_width: int = 480) -> str:
    """Encode compressed JPEG thumbnail as base64 string for API/UI preview."""
    height, width = frame_bgr.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        resized = cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = frame_bgr
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


class VideoProcessorService:
    """Handles video file validation, OpenCV metadata inspection, and frame extraction."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def validate_upload_metadata(self, filename: str, file_size_bytes: int) -> str:
        """Validate filename extension and file size limits before OpenCV inspection."""
        if not filename or not filename.strip():
            raise VideoValidationError("Uploaded video must have a valid filename.")

        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
            raise VideoValidationError(
                f"Unsupported video format '{ext or 'none'}'. Supported formats: {supported}."
            )

        if file_size_bytes <= 0:
            raise VideoValidationError("Uploaded video file is empty.")

        max_bytes = self._settings.max_upload_mb * 1024 * 1024
        if file_size_bytes > max_bytes:
            raise VideoValidationError(
                f"Video exceeds maximum allowed size of {self._settings.max_upload_mb} MB."
            )
        return ext

    def inspect_video(self, video_path: Path) -> VideoMetadata:
        """Inspect technical video properties using OpenCV."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise VideoValidationError("Unable to open video stream; file may be corrupted or unsupported.")

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            if math.isnan(fps) or fps <= 0.0 or fps > 240.0:
                fps = 0.0

            # Verify at least one readable frame exists
            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise VideoValidationError("Video contains no readable frames.")

            if width <= 0 or height <= 0:
                height, width = first_frame.shape[:2]

            if raw_count <= 0 or fps <= 0.0:
                counted = 1
                last_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                while True:
                    ret, _ = cap.read()
                    if not ret:
                        break
                    counted += 1
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    if pos_msec > last_msec:
                        last_msec = pos_msec
                raw_count = counted
                duration_sec = max(0.0, last_msec / 1000.0)
                if fps <= 0.0 and duration_sec > 0.0:
                    fps = raw_count / duration_sec
                elif fps <= 0.0:
                    fps = 1.0
                    duration_sec = raw_count / fps
            else:
                duration_sec = raw_count / fps

            return VideoMetadata(
                width=width,
                height=height,
                native_fps=round(fps, 3),
                raw_frame_count=raw_count,
                duration_sec=round(duration_sec, 3),
            )
        finally:
            cap.release()

    def process_video(
        self,
        video_id: str,
        video_path: Path,
        sampling_strategy: SamplingStrategy = SamplingStrategy.FIXED_INTERVAL,
        sample_interval_sec: float | None = None,
        max_frames: int | None = None,
        motion_threshold: float | None = None,
    ) -> VideoExtractionResult:
        """Validate, inspect, and extract timestamped frames with motion scores."""
        metadata = self.inspect_video(video_path)
        interval = sample_interval_sec or self._settings.frame_sample_seconds
        frame_cap = min(max_frames or self._settings.max_frames_per_video, self._settings.max_frames_per_video)
        threshold = (
            motion_threshold
            if motion_threshold is not None
            else self._settings.motion_delta_threshold
        )

        output_dir = self._settings.frames_dir / video_id
        output_dir.mkdir(parents=True, exist_ok=True)

        if sampling_strategy == SamplingStrategy.FIXED_INTERVAL:
            frames = self._extract_fixed_interval_frames(
                video_path=video_path,
                output_dir=output_dir,
                metadata=metadata,
                sample_interval_sec=interval,
                max_frames=frame_cap,
                motion_threshold=threshold,
            )
        elif sampling_strategy == SamplingStrategy.MOTION_BASED:
            frames = self._extract_motion_based_frames(
                video_path=video_path,
                output_dir=output_dir,
                metadata=metadata,
                scan_interval_sec=min(interval, 0.5),
                max_frames=frame_cap,
                motion_threshold=threshold,
            )
        else:
            raise VideoValidationError(f"Unsupported sampling strategy: {sampling_strategy}")

        logger.info(
            "Processed video %s (%dx%d, %.2ffps, %.2fs): extracted %d frames using %s.",
            video_id,
            metadata.width,
            metadata.height,
            metadata.native_fps,
            metadata.duration_sec,
            len(frames),
            sampling_strategy.value,
        )
        return VideoExtractionResult(metadata=metadata, frames=frames)

    def _save_extracted_frame(
        self,
        output_dir: Path,
        extracted_idx: int,
        raw_frame_number: int,
        timestamp_sec: float,
        frame_bgr: np.ndarray,
        sampling_strategy: SamplingStrategy,
        motion_score: float,
        motion_threshold: float,
    ) -> ExtractedFrameData:
        """Persist extracted JPEG frame to disk and build metadata record."""
        frame_filename = f"frame_{extracted_idx:04d}.jpg"
        frame_path = output_dir / frame_filename
        cv2.imwrite(str(frame_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        return ExtractedFrameData(
            frame_index=extracted_idx,
            raw_frame_number=raw_frame_number,
            timestamp_sec=round(timestamp_sec, 3),
            formatted_offset=format_offset(timestamp_sec),
            sampling_strategy=sampling_strategy,
            motion_score=motion_score,
            is_motion_significant=motion_score >= motion_threshold,
            image_path=str(frame_path),
            thumbnail_base64=_encode_thumbnail_base64(frame_bgr),
        )

    def _extract_fixed_interval_frames(
        self,
        video_path: Path,
        output_dir: Path,
        metadata: VideoMetadata,
        sample_interval_sec: float,
        max_frames: int,
        motion_threshold: float,
    ) -> list[ExtractedFrameData]:
        """Sample frames at fixed time intervals and score motion between sampled frames."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise VideoValidationError("Unable to reopen video for fixed-interval extraction.")

        try:
            fps = metadata.native_fps if metadata.native_fps > 0 else 1.0
            step_frames = max(1, int(round(sample_interval_sec * fps)))
            target_indices = self._build_fixed_target_indices(
                raw_frame_count=metadata.raw_frame_count,
                step_frames=step_frames,
                max_frames=max_frames,
            )

            extracted: list[ExtractedFrameData] = []
            prev_gray: np.ndarray | None = None
            raw_idx = 0
            target_ptr = 0

            while target_ptr < len(target_indices):
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                if raw_idx == target_indices[target_ptr]:
                    curr_gray = _prepare_gray_for_motion(frame_bgr)
                    motion_score = compute_motion_score(prev_gray, curr_gray)
                    timestamp_sec = raw_idx / fps
                    extracted.append(
                        self._save_extracted_frame(
                            output_dir=output_dir,
                            extracted_idx=len(extracted),
                            raw_frame_number=raw_idx,
                            timestamp_sec=timestamp_sec,
                            frame_bgr=frame_bgr,
                            sampling_strategy=SamplingStrategy.FIXED_INTERVAL,
                            motion_score=motion_score,
                            motion_threshold=motion_threshold,
                        )
                    )
                    prev_gray = curr_gray
                    target_ptr += 1
                raw_idx += 1

            return extracted
        finally:
            cap.release()

    def _extract_motion_based_frames(
        self,
        video_path: Path,
        output_dir: Path,
        metadata: VideoMetadata,
        scan_interval_sec: float,
        max_frames: int,
        motion_threshold: float,
    ) -> list[ExtractedFrameData]:
        """Sample frames driven by OpenCV motion deltas above motion_threshold.

        Always captures the baseline first frame, then scans at fine intervals
        and keeps frames exhibiting significant visual change relative to the
        last retained frame.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise VideoValidationError("Unable to reopen video for motion-based extraction.")

        try:
            fps = metadata.native_fps if metadata.native_fps > 0 else 1.0
            scan_step = max(1, int(round(scan_interval_sec * fps)))

            extracted: list[ExtractedFrameData] = []
            last_kept_gray: np.ndarray | None = None
            raw_idx = 0

            while len(extracted) < max_frames:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break

                if raw_idx == 0 or raw_idx % scan_step == 0:
                    curr_gray = _prepare_gray_for_motion(frame_bgr)
                    motion_score = compute_motion_score(last_kept_gray, curr_gray)
                    should_keep = raw_idx == 0 or motion_score >= motion_threshold

                    if should_keep:
                        timestamp_sec = raw_idx / fps
                        extracted.append(
                            self._save_extracted_frame(
                                output_dir=output_dir,
                                extracted_idx=len(extracted),
                                raw_frame_number=raw_idx,
                                timestamp_sec=timestamp_sec,
                                frame_bgr=frame_bgr,
                                sampling_strategy=SamplingStrategy.MOTION_BASED,
                                motion_score=motion_score,
                                motion_threshold=motion_threshold,
                            )
                        )
                        last_kept_gray = curr_gray

                raw_idx += 1

            return extracted
        finally:
            cap.release()

    @staticmethod
    def _build_fixed_target_indices(
        raw_frame_count: int, step_frames: int, max_frames: int
    ) -> list[int]:
        """Compute deterministic frame indices up to max_frames."""
        if raw_frame_count <= 0:
            return [0]
        indices: Iterable[int] = range(0, raw_frame_count, step_frames)
        selected: list[int] = []
        for idx in indices:
            selected.append(idx)
            if len(selected) >= max_frames:
                break
        return selected or [0]
