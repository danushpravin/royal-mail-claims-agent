"""Shared state shape for a future claims assessment workflow."""

from typing import TypedDict

from app.schemas.claim import ClaimAssessment, ClaimInput
from app.schemas.evidence import (
    ExtractedEvidence,
    ImageFindings,
    PolicyReference,
    TrackingInformation,
)


class ClaimAssessmentState(TypedDict, total=False):
    """Data passed between claim assessment workflow nodes."""

    claim: ClaimInput
    extracted_evidence: ExtractedEvidence | None
    image_findings: ImageFindings | None
    tracking_information: TrackingInformation | None
    retrieved_policies: list[PolicyReference]
    consistency_findings: list[str]
    assessment: ClaimAssessment
    errors: list[str]
