
"""Persistence repository using PyMongo with automatic, explicit in-memory fallback."""

from collections.abc import Callable
import logging
from threading import RLock
from typing import Any, TypeVar

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.config import Settings
from app.models import (
    AlertReviewRequest,
    AlertSeverity,
    FrameRecord,
    ReviewStatus,
    SecurityAlert,
    SecurityEventRecord,
    StorageMode,
    TelemetryRecord,
    TelemetrySourceType,
    VideoAnalysisRecord,
    VisionAnalysisStatus,
    VisionFrameAnalysis,
)
from app.models.schemas import utc_now

logger = logging.getLogger("drone_security_analyst.db")

T = TypeVar("T")


class DroneSecurityRepository:
    """Repository for videos, frames, telemetry, events, vision analyses and alerts."""

    VIDEOS_COLLECTION = "videos"
    FRAMES_COLLECTION = "extracted_frames"
    TELEMETRY_COLLECTION = "telemetry"
    EVENTS_COLLECTION = "security_events"
    VISION_ANALYSES_COLLECTION = "vision_analyses"
    ALERTS_COLLECTION = "security_alerts"

    def __init__(self, settings: Settings, force_fallback: bool = False) -> None:
        self._settings = settings
        self._lock = RLock()
        self._client: MongoClient | None = None
        self._db: Database | None = None
        self._indexes_initialized = False
        self._last_error: str | None = None
        self._force_fallback = force_fallback

        self._mem_videos: dict[str, dict[str, Any]] = {}
        self._mem_frames: dict[str, list[dict[str, Any]]] = {}
        self._mem_telemetry: list[dict[str, Any]] = []
        self._mem_events: list[dict[str, Any]] = []
        self._mem_vision_analyses: dict[tuple[str, str], dict[str, Any]] = {}
        self._mem_alerts: dict[str, dict[str, Any]] = {}

        if not self._force_fallback:
            self._connect()

    def _connect(self) -> bool:
        """Attempt to initialize and verify MongoDB connectivity."""
        if self._force_fallback:
            self._last_error = "MongoDB disabled (forced in-memory fallback mode)."
            return False

        try:
            client = MongoClient(
                self._settings.mongodb_uri,
                serverSelectionTimeoutMS=self._settings.mongodb_timeout_ms,
                connectTimeoutMS=self._settings.mongodb_timeout_ms,
                socketTimeoutMS=self._settings.mongodb_timeout_ms,
            )
            client.admin.command("ping")
            self._client = client
            self._db = client[self._settings.mongodb_db_name]
            self._ensure_indexes(self._db)
            self._last_error = None

            logger.info(
                "Connected to MongoDB database '%s'.",
                self._settings.mongodb_db_name,
            )
            return True

        except PyMongoError as exc:
            self._close_client_quietly()
            self._last_error = str(exc)
            logger.warning(
                "MongoDB unavailable (%s). Using in-memory fallback storage.",
                exc,
            )
            return False

    def _ensure_indexes(self, db: Database) -> None:
        """Create indexes for repository queries."""
        if self._indexes_initialized:
            return

        db[self.VIDEOS_COLLECTION].create_index(
            [("video_id", ASCENDING)], unique=True
        )
        db[self.VIDEOS_COLLECTION].create_index(
            [("created_at", DESCENDING)]
        )

        db[self.FRAMES_COLLECTION].create_index(
            [("video_id", ASCENDING), ("frame_index", ASCENDING)],
            unique=True,
        )
        db[self.FRAMES_COLLECTION].create_index(
            [("video_id", ASCENDING), ("timestamp_sec", ASCENDING)]
        )
        db[self.FRAMES_COLLECTION].create_index(
            [("indexed_labels", ASCENDING)]
        )

        db[self.TELEMETRY_COLLECTION].create_index(
            [("telemetry_id", ASCENDING)], unique=True
        )
        db[self.TELEMETRY_COLLECTION].create_index(
            [("video_id", ASCENDING), ("timestamp_sec", ASCENDING)]
        )
        db[self.TELEMETRY_COLLECTION].create_index(
            [("drone_id", ASCENDING)]
        )

        db[self.EVENTS_COLLECTION].create_index(
            [("event_id", ASCENDING)], unique=True
        )
        db[self.EVENTS_COLLECTION].create_index(
            [("video_id", ASCENDING), ("timestamp_sec", ASCENDING)]
        )
        db[self.EVENTS_COLLECTION].create_index(
            [("severity", ASCENDING)]
        )

        db[self.VISION_ANALYSES_COLLECTION].create_index(
            [("video_id", ASCENDING)]
        )
        db[self.VISION_ANALYSES_COLLECTION].create_index(
            [("frame_id", ASCENDING)]
        )
        db[self.VISION_ANALYSES_COLLECTION].create_index(
            [("frame_id", ASCENDING), ("analysis_version", ASCENDING)],
            unique=True,
        )
        db[self.VISION_ANALYSES_COLLECTION].create_index(
            [("video_id", ASCENDING), ("timestamp_sec", ASCENDING)]
        )

        db[self.ALERTS_COLLECTION].create_index(
            [("alert_id", ASCENDING)], unique=True
        )
        db[self.ALERTS_COLLECTION].create_index(
            [("video_id", ASCENDING), ("created_at", DESCENDING)]
        )
        db[self.ALERTS_COLLECTION].create_index(
            [("review_status", ASCENDING)]
        )
        db[self.ALERTS_COLLECTION].create_index(
            [("severity", ASCENDING)]
        )

        self._indexes_initialized = True

    def _close_client_quietly(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass

        self._client = None
        self._db = None
        self._indexes_initialized = False

    def close(self) -> None:
        """Close the MongoDB connection."""
        with self._lock:
            self._close_client_quietly()

    def check_health(self) -> tuple[StorageMode, bool, str | None]:
        """Return the active storage mode and MongoDB health."""
        with self._lock:
            if self._force_fallback:
                return StorageMode.IN_MEMORY_FALLBACK, False, self._last_error

            if self._client is None or self._db is None:
                if not self._connect():
                    return StorageMode.IN_MEMORY_FALLBACK, False, self._last_error

            try:
                assert self._client is not None
                self._client.admin.command("ping")
                self._last_error = None
                return StorageMode.MONGODB, True, None

            except PyMongoError as exc:
                self._close_client_quietly()
                self._last_error = str(exc)
                logger.warning(
                    "MongoDB health ping failed (%s). Falling back to memory.",
                    exc,
                )
                return StorageMode.IN_MEMORY_FALLBACK, False, self._last_error

    def _execute(
        self,
        mongo_op: Callable[[Database], T],
        fallback_op: Callable[[], T],
    ) -> tuple[T, StorageMode]:
        """Execute against MongoDB or use the in-memory fallback."""
        with self._lock:
            if not self._force_fallback:
                if self._db is None:
                    self._connect()

                if self._db is not None:
                    try:
                        result = mongo_op(self._db)
                        self._last_error = None
                        return result, StorageMode.MONGODB

                    except PyMongoError as exc:
                        self._close_client_quietly()
                        self._last_error = str(exc)
                        logger.error(
                            "MongoDB operation failed (%s); using memory fallback.",
                            exc,
                        )

            return fallback_op(), StorageMode.IN_MEMORY_FALLBACK

    @staticmethod
    def _strip_mongo_id(doc: dict[str, Any]) -> dict[str, Any]:
        cleaned = dict(doc)
        cleaned.pop("_id", None)
        return cleaned

    # ------------------------------------------------------------------
    # Videos
    # ------------------------------------------------------------------

    def save_video(
        self, video: VideoAnalysisRecord
    ) -> tuple[VideoAnalysisRecord, StorageMode]:
        payload = video.model_dump(mode="python")

        def _mongo(db: Database) -> VideoAnalysisRecord:
            to_store = dict(payload)
            to_store["storage_mode"] = StorageMode.MONGODB.value

            db[self.VIDEOS_COLLECTION].replace_one(
                {"video_id": video.video_id},
                to_store,
                upsert=True,
            )
            return VideoAnalysisRecord.model_validate(to_store)

        def _fallback() -> VideoAnalysisRecord:
            to_store = dict(payload)
            to_store["storage_mode"] = StorageMode.IN_MEMORY_FALLBACK.value
            self._mem_videos[video.video_id] = to_store
            return VideoAnalysisRecord.model_validate(to_store)

        return self._execute(_mongo, _fallback)

    def update_video(
        self, video_id: str, updates: dict[str, Any]
    ) -> tuple[VideoAnalysisRecord | None, StorageMode]:

        def _mongo(db: Database) -> VideoAnalysisRecord | None:
            doc = db[self.VIDEOS_COLLECTION].find_one_and_update(
                {"video_id": video_id},
                {"$set": updates},
                return_document=True,
            )
            if not doc:
                return None
            return VideoAnalysisRecord.model_validate(
                self._strip_mongo_id(doc)
            )

        def _fallback() -> VideoAnalysisRecord | None:
            existing = self._mem_videos.get(video_id)
            if not existing:
                return None
            existing.update(updates)
            return VideoAnalysisRecord.model_validate(existing)

        return self._execute(_mongo, _fallback)

    def get_video(
        self, video_id: str
    ) -> tuple[VideoAnalysisRecord | None, StorageMode]:

        def _mongo(db: Database) -> VideoAnalysisRecord | None:
            doc = db[self.VIDEOS_COLLECTION].find_one(
                {"video_id": video_id}
            )
            if not doc:
                return None
            return VideoAnalysisRecord.model_validate(
                self._strip_mongo_id(doc)
            )

        def _fallback() -> VideoAnalysisRecord | None:
            doc = self._mem_videos.get(video_id)
            return VideoAnalysisRecord.model_validate(doc) if doc else None

        return self._execute(_mongo, _fallback)

    def list_videos(
        self, limit: int = 50
    ) -> tuple[list[VideoAnalysisRecord], StorageMode]:

        def _mongo(db: Database) -> list[VideoAnalysisRecord]:
            cursor = (
                db[self.VIDEOS_COLLECTION]
                .find()
                .sort("created_at", DESCENDING)
                .limit(limit)
            )
            return [
                VideoAnalysisRecord.model_validate(self._strip_mongo_id(doc))
                for doc in cursor
            ]

        def _fallback() -> list[VideoAnalysisRecord]:
            docs = sorted(
                self._mem_videos.values(),
                key=lambda item: item["created_at"],
                reverse=True,
            )[:limit]
            return [VideoAnalysisRecord.model_validate(doc) for doc in docs]

        return self._execute(_mongo, _fallback)

    # ------------------------------------------------------------------
    # Extracted Frames
    # ------------------------------------------------------------------

    def save_frames(
        self, frames: list[FrameRecord]
    ) -> tuple[int, StorageMode]:
        if not frames:
            mode, _, _ = self.check_health()
            return 0, mode

        docs = [frame.model_dump(mode="python") for frame in frames]
        video_id = frames[0].video_id

        def _mongo(db: Database) -> int:
            db[self.FRAMES_COLLECTION].delete_many({"video_id": video_id})
            result = db[self.FRAMES_COLLECTION].insert_many(docs)
            return len(result.inserted_ids)

        def _fallback() -> int:
            self._mem_frames[video_id] = [dict(doc) for doc in docs]
            return len(docs)

        return self._execute(_mongo, _fallback)

    def get_frames_by_video(
        self,
        video_id: str,
        start_sec: float | None = None,
        end_sec: float | None = None,
        min_motion_score: float | None = None,
        only_motion_significant: bool = False,
        object_label: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[FrameRecord], int, StorageMode]:

        def _mongo(db: Database) -> tuple[list[FrameRecord], int]:
            query: dict[str, Any] = {"video_id": video_id}

            if start_sec is not None or end_sec is not None:
                ts_filter: dict[str, Any] = {}
                if start_sec is not None:
                    ts_filter["$gte"] = start_sec
                if end_sec is not None:
                    ts_filter["$lte"] = end_sec
                query["timestamp_sec"] = ts_filter

            if min_motion_score is not None:
                query["motion_score"] = {"$gte": min_motion_score}

            if only_motion_significant:
                query["is_motion_significant"] = True

            if object_label:
                query["indexed_labels"] = object_label.lower().strip()

            total = db[self.FRAMES_COLLECTION].count_documents(query)

            cursor = (
                db[self.FRAMES_COLLECTION]
                .find(query)
                .sort("timestamp_sec", ASCENDING)
                .skip(offset)
                .limit(limit)
            )

            items = [
                FrameRecord.model_validate(self._strip_mongo_id(doc))
                for doc in cursor
            ]
            return items, total

        def _fallback() -> tuple[list[FrameRecord], int]:
            all_docs = self._mem_frames.get(video_id, [])
            filtered: list[dict[str, Any]] = []
            norm_label = object_label.lower().strip() if object_label else None

            for doc in sorted(
                all_docs, key=lambda item: item["timestamp_sec"]
            ):
                if start_sec is not None and doc["timestamp_sec"] < start_sec:
                    continue
                if end_sec is not None and doc["timestamp_sec"] > end_sec:
                    continue
                if (
                    min_motion_score is not None
                    and doc.get("motion_score", 0.0) < min_motion_score
                ):
                    continue
                if (
                    only_motion_significant
                    and not doc.get("is_motion_significant", False)
                ):
                    continue
                if norm_label and norm_label not in doc.get("indexed_labels", []):
                    continue

                filtered.append(doc)

            total = len(filtered)
            sliced = filtered[offset: offset + limit]
            return [FrameRecord.model_validate(doc) for doc in sliced], total

        (items, total), mode = self._execute(_mongo, _fallback)
        return items, total, mode

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------

    def save_telemetry_many(
        self, records: list[TelemetryRecord]
    ) -> tuple[list[TelemetryRecord], StorageMode]:
        if not records:
            mode, _, _ = self.check_health()
            return [], mode

        docs = [record.model_dump(mode="python") for record in records]

        def _mongo(db: Database) -> list[TelemetryRecord]:
            db[self.TELEMETRY_COLLECTION].insert_many(docs)
            return [
                TelemetryRecord.model_validate(self._strip_mongo_id(doc))
                for doc in docs
            ]

        def _fallback() -> list[TelemetryRecord]:
            self._mem_telemetry.extend(dict(doc) for doc in docs)
            return [TelemetryRecord.model_validate(doc) for doc in docs]

        return self._execute(_mongo, _fallback)

    def list_telemetry(
        self,
        video_id: str | None = None,
        drone_id: str | None = None,
        source_type: TelemetrySourceType | None = None,
        is_simulated: bool | None = None,
        limit: int = 100,
    ) -> tuple[list[TelemetryRecord], StorageMode]:

        def _mongo(db: Database) -> list[TelemetryRecord]:
            query: dict[str, Any] = {}

            if video_id is not None:
                query["video_id"] = video_id
            if drone_id is not None:
                query["drone_id"] = drone_id
            if source_type is not None:
                query["source_type"] = source_type.value
            if is_simulated is not None:
                query["is_simulated"] = is_simulated

            cursor = (
                db[self.TELEMETRY_COLLECTION]
                .find(query)
                .sort(
                    [("recorded_at", DESCENDING), ("timestamp_sec", ASCENDING)]
                )
                .limit(limit)
            )

            return [
                TelemetryRecord.model_validate(self._strip_mongo_id(doc))
                for doc in cursor
            ]

        def _fallback() -> list[TelemetryRecord]:
            filtered: list[dict[str, Any]] = []

            for doc in self._mem_telemetry:
                if video_id is not None and doc.get("video_id") != video_id:
                    continue
                if drone_id is not None and doc.get("drone_id") != drone_id:
                    continue
                if (
                    source_type is not None
                    and doc.get("source_type") != source_type.value
                ):
                    continue
                if (
                    is_simulated is not None
                    and doc.get("is_simulated") != is_simulated
                ):
                    continue

                filtered.append(doc)

            filtered.sort(
                key=lambda item: (
                    item["recorded_at"],
                    -item["timestamp_sec"],
                ),
                reverse=True,
            )
            return [
                TelemetryRecord.model_validate(doc)
                for doc in filtered[:limit]
            ]

        return self._execute(_mongo, _fallback)

    # ------------------------------------------------------------------
    # Security Events
    # ------------------------------------------------------------------

    def save_security_events(
        self, events: list[SecurityEventRecord]
    ) -> tuple[list[SecurityEventRecord], StorageMode]:
        if not events:
            mode, _, _ = self.check_health()
            return [], mode

        docs = [event.model_dump(mode="python") for event in events]

        def _mongo(db: Database) -> list[SecurityEventRecord]:
            db[self.EVENTS_COLLECTION].insert_many(docs)
            return [
                SecurityEventRecord.model_validate(self._strip_mongo_id(doc))
                for doc in docs
            ]

        def _fallback() -> list[SecurityEventRecord]:
            self._mem_events.extend(dict(doc) for doc in docs)
            return [
                SecurityEventRecord.model_validate(doc)
                for doc in docs
            ]

        return self._execute(_mongo, _fallback)

    def list_security_events(
        self,
        video_id: str | None = None,
        severity: AlertSeverity | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> tuple[list[SecurityEventRecord], StorageMode]:

        def _mongo(db: Database) -> list[SecurityEventRecord]:
            query: dict[str, Any] = {}

            if video_id is not None:
                query["video_id"] = video_id
            if severity is not None:
                query["severity"] = severity.value
            if event_type is not None:
                query["event_type"] = event_type

            cursor = (
                db[self.EVENTS_COLLECTION]
                .find(query)
                .sort(
                    [("created_at", DESCENDING), ("timestamp_sec", ASCENDING)]
                )
                .limit(limit)
            )

            return [
                SecurityEventRecord.model_validate(self._strip_mongo_id(doc))
                for doc in cursor
            ]

        def _fallback() -> list[SecurityEventRecord]:
            filtered: list[dict[str, Any]] = []

            for doc in self._mem_events:
                if video_id is not None and doc.get("video_id") != video_id:
                    continue
                if (
                    severity is not None
                    and doc.get("severity") != severity.value
                ):
                    continue
                if event_type is not None and doc.get("event_type") != event_type:
                    continue

                filtered.append(doc)

            filtered.sort(
                key=lambda item: item["created_at"],
                reverse=True,
            )
            return [
                SecurityEventRecord.model_validate(doc)
                for doc in filtered[:limit]
            ]

        return self._execute(_mongo, _fallback)

    # ------------------------------------------------------------------
    # Vision Analyses
    # ------------------------------------------------------------------

    def save_vision_analyses(
        self, analyses: list[VisionFrameAnalysis]
    ) -> tuple[list[VisionFrameAnalysis], StorageMode]:
        if not analyses:
            mode, _, _ = self.check_health()
            return [], mode

        docs = [item.model_dump(mode="python") for item in analyses]

        def _mongo(db: Database) -> list[VisionFrameAnalysis]:
            collection = db[self.VISION_ANALYSES_COLLECTION]
            frames_collection = db[self.FRAMES_COLLECTION]

            for doc, item in zip(docs, analyses):
                collection.replace_one(
                    {
                        "frame_id": item.frame_id,
                        "analysis_version": item.analysis_version,
                    },
                    doc,
                    upsert=True,
                )

                if item.analysis_status == VisionAnalysisStatus.SUCCESS:
                    labels = list(
                        dict.fromkeys(
                            obj.label for obj in item.detected_objects
                        )
                    )
                    frames_collection.update_one(
                        {"frame_id": item.frame_id},
                        {
                            "$set": {
                                "vision_analysis": doc,
                                "indexed_labels": labels,
                            }
                        },
                    )

            return [
                VisionFrameAnalysis.model_validate(self._strip_mongo_id(doc))
                for doc in docs
            ]

        def _fallback() -> list[VisionFrameAnalysis]:
            for doc, item in zip(docs, analyses):
                key = (item.frame_id, item.analysis_version)
                self._mem_vision_analyses[key] = dict(doc)

                if item.analysis_status == VisionAnalysisStatus.SUCCESS:
                    labels = list(
                        dict.fromkeys(
                            obj.label for obj in item.detected_objects
                        )
                    )

                    for frame_doc in self._mem_frames.get(item.video_id, []):
                        if frame_doc.get("frame_id") == item.frame_id:
                            frame_doc["vision_analysis"] = dict(doc)
                            frame_doc["indexed_labels"] = labels
                            break

            return [
                VisionFrameAnalysis.model_validate(doc)
                for doc in docs
            ]

        return self._execute(_mongo, _fallback)

    def list_vision_analyses(
        self,
        video_id: str,
        analysis_version: str | None = None,
        status_filter: VisionAnalysisStatus | None = None,
        limit: int = 200,
    ) -> tuple[list[VisionFrameAnalysis], StorageMode]:

        def _mongo(db: Database) -> list[VisionFrameAnalysis]:
            query: dict[str, Any] = {"video_id": video_id}

            if analysis_version is not None:
                query["analysis_version"] = analysis_version
            if status_filter is not None:
                query["analysis_status"] = status_filter.value

            cursor = (
                db[self.VISION_ANALYSES_COLLECTION]
                .find(query)
                .sort("timestamp_sec", ASCENDING)
                .limit(limit)
            )

            return [
                VisionFrameAnalysis.model_validate(self._strip_mongo_id(doc))
                for doc in cursor
            ]

        def _fallback() -> list[VisionFrameAnalysis]:
            filtered: list[dict[str, Any]] = []

            for doc in self._mem_vision_analyses.values():
                if doc.get("video_id") != video_id:
                    continue
                if (
                    analysis_version is not None
                    and doc.get("analysis_version") != analysis_version
                ):
                    continue
                if (
                    status_filter is not None
                    and doc.get("analysis_status") != status_filter.value
                ):
                    continue

                filtered.append(doc)

            filtered.sort(
                key=lambda item: item.get("timestamp_sec", 0.0)
            )
            return [
                VisionFrameAnalysis.model_validate(doc)
                for doc in filtered[:limit]
            ]

        return self._execute(_mongo, _fallback)

    # ------------------------------------------------------------------
    # Security Alerts and Human Review
    # ------------------------------------------------------------------

    def save_security_alerts(
        self, alerts: list[SecurityAlert]
    ) -> tuple[list[SecurityAlert], StorageMode]:
        """Insert or update generated security alerts."""

        if not alerts:
            mode, _, _ = self.check_health()
            return [], mode

        docs = [alert.model_dump(mode="python") for alert in alerts]

        def _mongo(db: Database) -> list[SecurityAlert]:
            collection = db[self.ALERTS_COLLECTION]

            for doc in docs:
                collection.replace_one(
                    {"alert_id": doc["alert_id"]},
                    doc,
                    upsert=True,
                )

            return [
                SecurityAlert.model_validate(self._strip_mongo_id(doc))
                for doc in docs
            ]

        def _fallback() -> list[SecurityAlert]:
            for doc in docs:
                self._mem_alerts[doc["alert_id"]] = dict(doc)

            return [
                SecurityAlert.model_validate(doc)
                for doc in docs
            ]

        return self._execute(_mongo, _fallback)

    def list_security_alerts(
        self,
        video_id: str | None = None,
        severity: AlertSeverity | None = None,
        review_status: ReviewStatus | None = None,
        limit: int = 100,
    ) -> tuple[list[SecurityAlert], StorageMode]:
        """Retrieve alerts with optional video, severity and review filters."""

        def _mongo(db: Database) -> list[SecurityAlert]:
            query: dict[str, Any] = {}

            if video_id is not None:
                query["video_id"] = video_id
            if severity is not None:
                query["severity"] = severity.value
            if review_status is not None:
                query["review_status"] = review_status.value

            cursor = (
                db[self.ALERTS_COLLECTION]
                .find(query)
                .sort("created_at", DESCENDING)
                .limit(limit)
            )

            return [
                SecurityAlert.model_validate(self._strip_mongo_id(doc))
                for doc in cursor
            ]

        def _fallback() -> list[SecurityAlert]:
            filtered = []

            for doc in self._mem_alerts.values():
                if video_id is not None and doc.get("video_id") != video_id:
                    continue

                if (
                    severity is not None
                    and doc.get("severity") != severity.value
                ):
                    continue

                if (
                    review_status is not None
                    and doc.get("review_status") != review_status.value
                ):
                    continue

                filtered.append(doc)

            filtered.sort(
                key=lambda item: item.get("created_at"),
                reverse=True,
            )

            return [
                SecurityAlert.model_validate(doc)
                for doc in filtered[:limit]
            ]

        return self._execute(_mongo, _fallback)

    def get_security_alert(
        self, alert_id: str
    ) -> tuple[SecurityAlert | None, StorageMode]:
        """Retrieve one alert by its ID."""

        def _mongo(db: Database) -> SecurityAlert | None:
            doc = db[self.ALERTS_COLLECTION].find_one(
                {"alert_id": alert_id}
            )

            if not doc:
                return None

            return SecurityAlert.model_validate(
                self._strip_mongo_id(doc)
            )

        def _fallback() -> SecurityAlert | None:
            doc = self._mem_alerts.get(alert_id)

            if not doc:
                return None

            return SecurityAlert.model_validate(doc)

        return self._execute(_mongo, _fallback)

    def review_security_alert(
        self,
        alert_id: str,
        request: AlertReviewRequest,
    ) -> tuple[SecurityAlert | None, StorageMode]:
        """Record a human review decision for an alert."""

        updates = {
            "review_status": request.decision.value,
            "reviewer_id": request.reviewer_id,
            "reviewer_note": request.reviewer_note,
            "reviewed_at": utc_now(),
        }

        def _mongo(db: Database) -> SecurityAlert | None:
            doc = db[self.ALERTS_COLLECTION].find_one_and_update(
                {"alert_id": alert_id},
                {"$set": updates},
                return_document=True,
            )

            if not doc:
                return None

            return SecurityAlert.model_validate(
                self._strip_mongo_id(doc)
            )

        def _fallback() -> SecurityAlert | None:
            doc = self._mem_alerts.get(alert_id)

            if not doc:
                return None

            doc.update(updates)
            return SecurityAlert.model_validate(doc)

        return self._execute(_mongo, _fallback)
