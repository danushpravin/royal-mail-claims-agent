"""Structured intermediate results produced by workflow nodes."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ClaimType(StrEnum):
    """The two complaint types handled by this prototype."""

    DAMAGED_PARCEL = "damaged_parcel"
    LATE_OR_NOT_RECEIVED = "late_or_not_received"


class ExtractedEvidence(BaseModel):
    """Facts extracted from the customer description and proof-of-value document."""

    model_config = ConfigDict(extra="forbid")

    claim_type: ClaimType | None = None
    item_description: str | None = None
    claimed_value: str | None = None
    proof_of_posting_evidence: str | None = None
    proof_of_value_evidence: str | None = None
    missing_information: list[str] = Field(default_factory=list)


class ImageFindings(BaseModel):
    """Visual observations from the submitted packaging and contents photos."""

    model_config = ConfigDict(extra="forbid")

    packaging_observations: list[str] = Field(default_factory=list)
    contents_observations: list[str] = Field(default_factory=list)
    damage_visible: bool | None = None


class PolicyReference(BaseModel):
    """A retrieved section from the synthetic claims policy."""

    model_config = ConfigDict(extra="forbid")

    section_id: str
    content: str


class TrackingEvent(BaseModel):
    """One event returned by the synthetic tracking database."""

    model_config = ConfigDict(extra="forbid")

    event_type: str
    location: str | None = None
    time: str | None = None


class TrackingInformation(BaseModel):
    """Tracking record and events found for the submitted reference."""

    model_config = ConfigDict(extra="forbid")

    tracking_reference: str
    found: bool
    posting_status: str | None = None
    accepted_at: str | None = None
    origin: str | None = None
    destination: str | None = None
    posting_verified: bool = False
    events: list[TrackingEvent] = Field(default_factory=list)


class AssessmentAnalysis(BaseModel):
    """Structured model output used to assemble a safe assessment result."""

    model_config = ConfigDict(extra="forbid")

    consistency_findings: list[str] = Field(default_factory=list)
    contradictions_detected: bool = False
    missing_information: list[str] = Field(default_factory=list)
    requestable_information: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    policy_references: list[str] = Field(default_factory=list)
