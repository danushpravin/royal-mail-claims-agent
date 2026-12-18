"""Synthesize evidence and enforce non-final assessment routing."""

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import get_gemini_chat_model
from app.schemas.claim import ClaimAssessment, ClaimInput, RecommendedAction
from app.schemas.evidence import (
    AssessmentAnalysis,
    ClaimType,
    ExtractedEvidence,
    ImageFindings,
    PolicyReference,
    TrackingInformation,
)
from app.state import ClaimAssessmentState

logger = logging.getLogger(__name__)
LOW_CONFIDENCE_THRESHOLD = 0.6


def _evidence_payload(state: ClaimAssessmentState) -> dict[str, Any]:
    evidence = state.get("extracted_evidence")
    images = state.get("image_findings")
    return {
        "extracted_evidence": (
            evidence.model_dump(exclude_none=True) if isinstance(evidence, ExtractedEvidence) else {}
        ),
        "image_findings": images.model_dump() if isinstance(images, ImageFindings) else {},
    }


def _assessment_evidence(state: ClaimAssessmentState) -> dict[str, Any]:
    evidence = _evidence_payload(state)
    result = dict(evidence["extracted_evidence"])
    if evidence["image_findings"]:
        result["image_findings"] = evidence["image_findings"]
    return result


def _fallback_assessment(state: ClaimAssessmentState) -> ClaimAssessment:
    extracted = state.get("extracted_evidence")
    tracking = state.get("tracking_information")
    return ClaimAssessment(
        claim_type=extracted.claim_type if isinstance(extracted, ExtractedEvidence) else None,
        extracted_evidence=_assessment_evidence(state),
        tracking_information=tracking if isinstance(tracking, TrackingInformation) else None,
        evidence_consistency_findings=[
            "Consistency assessment was not completed because evidence processing failed."
        ],
        missing_information=["Automated assessment could not be completed; human review is required."],
        requestable_information=[],
        contradictions_detected=False,
        policy_references=[
            policy.section_id
            for policy in state.get("retrieved_policies", [])
            if isinstance(policy, PolicyReference)
        ],
        confidence=0.0,
        recommended_next_action=RecommendedAction.HUMAN_REVIEW,
        human_review_required=True,
    )


def assess_claim(state: ClaimAssessmentState) -> dict[str, Any]:
    """Produce a structured assessment; failures always result in human review."""
    errors = list(state.get("errors", []))
    if errors:
        assessment = _fallback_assessment(state)
        return {
            "consistency_findings": assessment.evidence_consistency_findings,
            "assessment": assessment,
        }

    try:
        claim = state.get("claim")
        if claim is None:
            raise ValueError("Claim input is missing")
        if not isinstance(claim, ClaimInput):
            claim = ClaimInput.model_validate(claim)
        extracted = state.get("extracted_evidence")
        images = state.get("image_findings")
        tracking = state.get("tracking_information")
        if extracted is None or tracking is None:
            raise ValueError("Required evidence or tracking verification is unavailable")

        policies = state.get("retrieved_policies", [])
        policy_context = [
            {"section_id": item.section_id, "content": item.content}
            for item in policies
            if isinstance(item, PolicyReference)
        ]
        if not policy_context:
            raise ValueError("No synthetic policy sections were retrieved")

        payload = {
            "claim": claim.model_dump(),
            "extracted_evidence": extracted.model_dump(),
            "image_findings": images.model_dump() if images is not None else None,
            "tracking_information": tracking.model_dump(),
            "retrieved_policy_sections": policy_context,
        }
        structured_model = get_gemini_chat_model().with_structured_output(AssessmentAnalysis)
        result = structured_model.invoke(
            [
                SystemMessage(
                    content=(
                        "Assess consistency using only supplied evidence and policy excerpts. "
                        "Identify contradictions separately from missing information. "
                        "Only mark missing information requestable when a claimant could "
                        "provide it. A late/not-received claim does not need purchase receipts "
                        "or damage photos. Uploaded receipts are not authenticated by this "
                        "prototype. Never approve or decline a claim."
                    )
                ),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        )
        analysis = AssessmentAnalysis.model_validate(result)
        findings = list(analysis.consistency_findings)
        requestable = list(dict.fromkeys(analysis.requestable_information))
        missing_information = list(dict.fromkeys(analysis.missing_information))
        contradictions = analysis.contradictions_detected

        if extracted.claim_type is None:
            findings.append("The claim type could not be determined from the submitted description.")
        else:
            if extracted.claim_type is ClaimType.DAMAGED_PARCEL:
                for item in extracted.missing_information:
                    missing_information.append(item)
                    requestable.append(item)
                missing_images = (
                    images.missing_images
                    if images is not None
                    else ["packaging image", "contents image"]
                )
                for image in missing_images:
                    item = f"Provide the {image} for the damaged-parcel claim."
                    missing_information.append(item)
                    requestable.append(item)

            if not tracking.found:
                missing_information.append("A matching tracking reference was not found.")
                requestable.append(
                    "Provide a tracking reference present in the synthetic tracking records."
                )
            elif not tracking.posting_verified:
                missing_information.append(
                    "The tracking record does not confirm that the parcel was posted."
                )
                requestable.append("Provide proof of posting for this tracking reference.")
            elif extracted.claim_type is ClaimType.LATE_OR_NOT_RECEIVED:
                delivered = any("deliver" in event.event_type.casefold() for event in tracking.events)
                if not delivered:
                    findings.append(
                        "Tracking has no delivery event, and the synthetic data has no promised "
                        "delivery date to determine whether the parcel is late."
                    )
                else:
                    contradictions = True
                    findings.append(
                        "A delivery event is recorded, which conflicts with the report that "
                        "the parcel was not received."
                    )

        if (
            extracted.claim_type is None
            or contradictions
            or (
                extracted.claim_type is ClaimType.LATE_OR_NOT_RECEIVED
                and tracking.found
                and tracking.posting_verified
            )
        ):
            action = RecommendedAction.HUMAN_REVIEW
        elif requestable:
            action = RecommendedAction.REQUEST_INFORMATION
        elif analysis.confidence < LOW_CONFIDENCE_THRESHOLD:
            action = RecommendedAction.HUMAN_REVIEW
        else:
            action = RecommendedAction.ASSESSMENT_COMPLETE

        assessment = ClaimAssessment(
            claim_type=extracted.claim_type,
            extracted_evidence=_assessment_evidence(state),
            tracking_information=tracking,
            evidence_consistency_findings=findings,
            missing_information=list(dict.fromkeys(missing_information)),
            requestable_information=list(dict.fromkeys(requestable)),
            contradictions_detected=contradictions,
            policy_references=list(dict.fromkeys(analysis.policy_references)),
            confidence=analysis.confidence,
            recommended_next_action=action,
            human_review_required=action is RecommendedAction.HUMAN_REVIEW,
        )
        return {"consistency_findings": findings, "assessment": assessment}
    except Exception as exc:
        logger.exception("Claim assessment failed")
        errors.append(f"Claim assessment failed: {type(exc).__name__}")
        fallback = _fallback_assessment(state)
        return {
            "errors": errors,
            "consistency_findings": fallback.evidence_consistency_findings,
            "assessment": fallback,
        }
