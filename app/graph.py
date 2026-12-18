"""Sequential LangGraph workflow and terminal routing."""

from langgraph.graph import END, StateGraph

from app.nodes.assess_claim import assess_claim
from app.nodes.extract_claim import extract_claim
from app.nodes.inspect_images import inspect_images
from app.nodes.retrieve_policy import retrieve_policy
from app.nodes.verify_tracking import verify_tracking
from app.schemas.claim import RecommendedAction
from app.schemas.evidence import ClaimType, ExtractedEvidence
from app.state import ClaimAssessmentState


def route_after_tracking(state: ClaimAssessmentState) -> str:
    """Inspect photos for damage claims; use tracking and policy for delivery claims."""
    evidence = state.get("extracted_evidence")
    if isinstance(evidence, ExtractedEvidence) and evidence.claim_type is ClaimType.DAMAGED_PARCEL:
        return "inspect_images"
    return "retrieve_policy"


def route_after_assessment(state: ClaimAssessmentState) -> str:
    """Select a safe terminal outcome from processing results and assessment findings."""
    assessment = state.get("assessment")
    if state.get("errors") or assessment is None:
        return RecommendedAction.HUMAN_REVIEW.value
    if (
        assessment.human_review_required
        or assessment.contradictions_detected
    ):
        return RecommendedAction.HUMAN_REVIEW.value
    if assessment.requestable_information:
        return RecommendedAction.REQUEST_INFORMATION.value
    if assessment.confidence < 0.6:
        return RecommendedAction.HUMAN_REVIEW.value
    return RecommendedAction.ASSESSMENT_COMPLETE.value


def build_claim_graph():
    """Build and compile the four-node sequential assessment graph."""
    graph = StateGraph(ClaimAssessmentState)
    graph.add_node("extract_claim", extract_claim)
    graph.add_node("verify_tracking", verify_tracking)
    graph.add_node("inspect_images", inspect_images)
    graph.add_node("retrieve_policy", retrieve_policy)
    graph.add_node("assess_claim", assess_claim)

    graph.set_entry_point("extract_claim")
    graph.add_edge("extract_claim", "verify_tracking")
    graph.add_conditional_edges(
        "verify_tracking",
        route_after_tracking,
        {
            "inspect_images": "inspect_images",
            "retrieve_policy": "retrieve_policy",
        },
    )
    graph.add_edge("inspect_images", "retrieve_policy")
    graph.add_edge("retrieve_policy", "assess_claim")
    graph.add_conditional_edges(
        "assess_claim",
        route_after_assessment,
        {
            RecommendedAction.HUMAN_REVIEW.value: END,
            RecommendedAction.REQUEST_INFORMATION.value: END,
            RecommendedAction.ASSESSMENT_COMPLETE.value: END,
        },
    )
    return graph.compile()
