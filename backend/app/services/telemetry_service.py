
"""Drone telemetry validation, alignment, and explicit simulated-telemetry generation."""

from datetime import datetime, timedelta
import logging

from app.models import (
    SimulatedTelemetryConfig,
    TelemetryIngestRequest,
    TelemetryRecord,
    TelemetrySourceType,
)

logger = logging.getLogger("drone_security_analyst.telemetry")

SIMULATED_PROFILES: dict[str, dict[str, object]] = {
    "daytime_gate_patrol": {
        "start_clock_time": "12:00:00",
        "default_zone": "main_gate",
        "altitude_m": 18.0,
        "base_lat": 37.7749,
        "base_lon": -122.4194,
        "speed_mps": 3.5,
        "flight_mode": "AUTO_PATROL",
    },
    "midnight_gate_patrol": {
        "start_clock_time": "00:00:45",
        "default_zone": "main_gate",
        "altitude_m": 15.0,
        "base_lat": 37.7751,
        "base_lon": -122.4191,
        "speed_mps": 2.0,
        "flight_mode": "NIGHT_OVERWATCH",
    },
    "perimeter_sweep": {
        "start_clock_time": "15:30:00",
        "default_zone": "north_perimeter",
        "altitude_m": 25.0,
        "base_lat": 37.7755,
        "base_lon": -122.4188,
        "speed_mps": 5.2,
        "flight_mode": "PERIMETER_SCAN",
    },
}


def advance_clock_time(start_clock_time: str, offset_sec: float) -> str:
    """Advance an HH:MM:SS clock time by offset_sec, wrapping cleanly at 24h."""
    base_dt = datetime.strptime(start_clock_time, "%H:%M:%S")
    shifted = base_dt + timedelta(seconds=offset_sec)
    return shifted.strftime("%H:%M:%S")


class TelemetryService:
    """Handles validation of ingested telemetry and generation of labeled sample telemetry."""

    def validate_ingest_batch(
        self, requests: list[TelemetryIngestRequest]
    ) -> list[TelemetryRecord]:
        """Convert validated ingest requests into persisted TelemetryRecord objects."""
        records = [req.to_record() for req in requests]
        real_count = sum(1 for record in records if not record.is_simulated)
        simulated_count = len(records) - real_count

        logger.info(
            "Validated %d telemetry record(s): real=%d, simulated=%d.",
            len(records),
            real_count,
            simulated_count,
        )
        return records

    def generate_simulated_telemetry_for_timestamps(
        self,
        video_id: str,
        timestamps_sec: list[float],
        drone_id: str = "sim-drone-01",
        config: SimulatedTelemetryConfig | None = None,
    ) -> list[TelemetryRecord]:
        """Generate explicitly labeled simulated telemetry aligned to video timestamps.

        Signal strength generated here is SAMPLE DATA, not a real RF measurement.
        """
        cfg = config or SimulatedTelemetryConfig()

        profile_defaults = SIMULATED_PROFILES.get(
            cfg.profile_name,
            SIMULATED_PROFILES["daytime_gate_patrol"],
        )

        base_lat = float(profile_defaults["base_lat"])
        base_lon = float(profile_defaults["base_lon"])
        base_speed = float(profile_defaults["speed_mps"])
        flight_mode = str(profile_defaults["flight_mode"])
        start_clock = cfg.start_clock_time or str(
            profile_defaults["start_clock_time"]
        )

        records: list[TelemetryRecord] = []

        for idx, ts in enumerate(timestamps_sec):
            clock_time = advance_clock_time(start_clock, ts)

            # Deterministic simulated patrol movement.
            lat = round(base_lat + (idx * 0.00003), 6)
            lon = round(base_lon + (idx * 0.00002), 6)
            heading = round((idx * 12.0) % 360.0, 2)
            battery = round(max(15.0, 96.0 - (ts * 0.08)), 2)

            # Clearly simulated signal-strength sample.
            signal = round(max(55.0, 94.0 - (ts * 0.12)), 2)

            records.append(
                TelemetryRecord(
                    video_id=video_id,
                    drone_id=drone_id,
                    timestamp_sec=round(ts, 3),
                    clock_time=clock_time,
                    zone=cfg.default_zone,
                    latitude=lat,
                    longitude=lon,
                    altitude_m=cfg.altitude_m,
                    heading_deg=heading,
                    speed_mps=base_speed,
                    battery_pct=battery,
                    signal_pct=signal,
                    flight_mode=flight_mode,
                    drone_status="simulated_patrol",
                    source_type=TelemetrySourceType.SIMULATED,
                    is_simulated=True,
                    simulation_profile=cfg.profile_name,
                    raw_metadata={
                        "provenance": "SIMULATED_SAMPLE_DATA",
                        "note": (
                            "Generated simulated telemetry aligned to video "
                            "frame timestamps."
                        ),
                        "signal_provenance": "SIMULATED_SAMPLE_VALUE_NOT_REAL_RF_DATA",
                    },
                )
            )

        return records

    def align_real_telemetry_to_timestamps(
        self,
        video_id: str,
        timestamps_sec: list[float],
        real_records: list[TelemetryRecord],
        fallback_drone_id: str = "drone-dock-01",
    ) -> list[TelemetryRecord]:
        """Align supplied telemetry to extracted frame timestamps by nearest match.

        Real signal values are preserved when supplied. No signal value is invented
        for real telemetry when the source does not provide one.
        """
        if not real_records:
            raise ValueError(
                "Cannot align real telemetry: no real telemetry records provided."
            )

        aligned: list[TelemetryRecord] = []

        for ts in timestamps_sec:
            nearest = min(
                real_records,
                key=lambda record: abs(record.timestamp_sec - ts),
            )

            aligned.append(
                TelemetryRecord(
                    video_id=video_id,
                    drone_id=nearest.drone_id or fallback_drone_id,
                    timestamp_sec=round(ts, 3),
                    recorded_at=nearest.recorded_at,
                    clock_time=nearest.clock_time,
                    zone=nearest.zone,
                    latitude=nearest.latitude,
                    longitude=nearest.longitude,
                    altitude_m=nearest.altitude_m,
                    heading_deg=nearest.heading_deg,
                    speed_mps=nearest.speed_mps,
                    battery_pct=nearest.battery_pct,
                    signal_pct=nearest.signal_pct,
                    flight_mode=nearest.flight_mode,
                    drone_status=nearest.drone_status,
                    source_type=nearest.source_type,
                    is_simulated=nearest.is_simulated,
                    simulation_profile=nearest.simulation_profile,
                    raw_metadata={
                        **nearest.raw_metadata,
                        "aligned_from_telemetry_id": nearest.telemetry_id,
                        "alignment_delta_sec": round(
                            abs(nearest.timestamp_sec - ts), 3
                        ),
                    },
                )
            )

        return aligned
