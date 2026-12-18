"""Structured input and output contracts for a parcel damage claim."""

from enum import StrEnum

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.evidence import ClaimType, TrackingInformation


class RecommendedAction(StrEnum):
    """Non-final outcomes available to the prototype."""

    REQUEST_INFORMATION = "request_information"
    HUMAN_REVIEW = "human_review"
    ASSESSMENT_COMPLETE = "assessment_complete"


class ClaimInput(BaseModel):
    """Claim details and references to its supporting evidence files."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    claim_reference: str = Field(min_length=1, description="Unique synthetic claim identifier")
    tracking_reference: str = Field(min_length=1, description="Synthetic parcel tracking identifier")
    customer_description: str = Field(min_length=1)
    packaging_image: str = Field(min_length=1, description="Path or identifier for the packaging photo")
    contents_image: str = Field(min_length=1, description="Path or identifier for the contents photo")
    proof_of_value_document: str = Field(
        min_length=1, description="Path or identifier for the proof-of-value document"
    )

    @field_validator(
        "claim_reference",
        "tracking_reference",
        "customer_description",
        "packaging_image",
        "contents_image",
        "proof_of_value_document",
    )
    @classmethod
    def reject_blank_values(cls, value: str) -> str:
        """Reject whitespace-only values after the model strips surrounding whitespace."""
        if not value:
            raise ValueError("must not be blank")
        return value


class ClaimAssessment(BaseModel):
    """Structured assessment result, including rationale and routing recommendation."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    claim_type: ClaimType | None = None
    extracted_evidence: dict[str, Any] = Field(
        description="Evidence details extracted from the claim and submitted files"
    )
    tracking_information: TrackingInformation | None = None
    evidence_consistency_findings: list[str] = Field(
        description="Findings about whether claim details and evidence agree"
    )
    missing_information: list[str] = Field(
        description="Evidence or details still needed to assess the claim"
    )
    requestable_information: list[str] = Field(
        default_factory=list,
        description="Missing evidence that can reasonably be requested from the claimant",
    )
    contradictions_detected: bool = Field(
        default=False, description="Whether material evidence contradictions were found"
    )
    policy_references: list[str] = Field(
        description="Relevant section identifiers from the synthetic claims policy"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Assessment confidence from 0 to 1")
    recommended_next_action: RecommendedAction
    human_review_required: bool
