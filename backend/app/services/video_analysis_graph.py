
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class VideoAnalysisState(TypedDict, total=False):
    video_id: str
    video_metadata: dict
    frames: list
    vision_analyses: list
    telemetry: list
    validated_evidence: list
    cross_frame_findings: list
    security_alerts: list
    recommendations: list
    video_summary: str
    errors: list


def validate_evidence(state: VideoAnalysisState):
    """Keep successfully analyzed results containing usable evidence."""

    valid = []

    for analysis in state.get("vision_analyses", []):
        if analysis.get("analysis_status") != "success":
            continue

        if (
            analysis.get("security_observations")
            or analysis.get("detected_objects")
            or analysis.get("scene_description")
            or analysis.get("observation")
        ):
            valid.append(analysis)

    return {
        "validated_evidence": valid,
        "errors": state.get("errors", [])
    }


def cross_frame_reasoning(state: VideoAnalysisState):
    """Count each detected object only once per frame."""

    object_frames = {}

    for analysis in state.get("validated_evidence", []):
        frame_id = analysis.get("frame_id")
        timestamp = analysis.get("timestamp_sec")

        labels_in_frame = set()

        for obj in analysis.get("detected_objects", []):
            label = obj.get("label")

            if label:
                labels_in_frame.add(str(label).strip().lower())

        for label in labels_in_frame:
            if not label:
                continue

            object_frames.setdefault(label, {})[frame_id] = {
                "frame_id": frame_id,
                "timestamp_sec": timestamp
            }

    findings = []

    for label, frame_evidence in object_frames.items():
        appearances = list(frame_evidence.values())

        findings.append({
            "object": label,
            "appearance_count": len(appearances),
            "evidence": appearances
        })

    return {"cross_frame_findings": findings}


def evaluate_security_rules(state: VideoAnalysisState):
    """Create conservative, evidence-based security alerts."""

    alerts = []

    for analysis in state.get("validated_evidence", []):
        for observation in analysis.get("security_observations", []):
            description = (
                observation.get("observation")
                or observation.get("description")
            )

            if not description:
                continue

            severity = str(
                observation.get("severity", "LOW")
            ).upper()

            if severity not in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
                severity = "LOW"

            alerts.append({
                "video_id": state.get("video_id"),
                "severity": severity,
                "description": description,
                "frame_id": analysis.get("frame_id"),
                "timestamp_sec": analysis.get("timestamp_sec"),
                "status": "pending_review"
            })

    return {"security_alerts": alerts}


def generate_recommendations(state: VideoAnalysisState):
    """Generate human-review recommendations."""

    recommendations = []

    for alert in state.get("security_alerts", []):
        recommendations.append({
            "severity": alert["severity"],
            "recommendation": (
                "Request human review of this observation "
                "and inspect the supporting frame."
            ),
            "frame_id": alert["frame_id"]
        })

    if not recommendations:
        recommendations.append({
            "severity": "INFO",
            "recommendation": (
                "No security observations were returned. "
                "This does not establish that the video is threat-free."
            )
        })

    return {"recommendations": recommendations}


def generate_video_summary(state: VideoAnalysisState):
    """Generate a summary of the analysis."""

    count = len(state.get("validated_evidence", []))
    alert_count = len(state.get("security_alerts", []))

    summary = (
        f"The video has {count} successfully analyzed vision "
        f"results and {alert_count} security observations "
        f"requiring review."
    )

    return {"video_summary": summary}


def build_video_analysis_graph():
    """Build and compile the LangGraph video analysis workflow."""

    graph = StateGraph(VideoAnalysisState)

    graph.add_node("validate_evidence", validate_evidence)
    graph.add_node("cross_frame_reasoning", cross_frame_reasoning)
    graph.add_node("evaluate_security_rules", evaluate_security_rules)
    graph.add_node("generate_recommendations", generate_recommendations)
    graph.add_node("generate_video_summary", generate_video_summary)

    graph.add_edge(START, "validate_evidence")
    graph.add_edge("validate_evidence", "cross_frame_reasoning")
    graph.add_edge("cross_frame_reasoning", "evaluate_security_rules")
    graph.add_edge("evaluate_security_rules", "generate_recommendations")
    graph.add_edge("generate_recommendations", "generate_video_summary")
    graph.add_edge("generate_video_summary", END)

    return graph.compile()
