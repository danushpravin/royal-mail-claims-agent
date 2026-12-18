import pytest
from pydantic import ValidationError

from app.schemas.claim import ClaimAssessment, ClaimInput, RecommendedAction


def valid_claim_data() -> dict[str, str]:
    return {
        "claim_reference": "CLM-SYN-001",
        "tracking_reference": "TRK-SYN-001",
        "customer_description": "The parcel arrived with a crushed corner.",
        "packaging_image": "uploads/packaging.jpg",
        "contents_image": "uploads/contents.jpg",
        "proof_of_value_document": "uploads/receipt.pdf",
    }


def test_claim_input_accepts_complete_claim() -> None:
    claim = ClaimInput.model_validate(valid_claim_data())

    assert claim.claim_reference == "CLM-SYN-001"
    assert claim.packaging_image == "uploads/packaging.jpg"


@pytest.mark.parametrize(
    "field",
    [
        "claim_reference",
        "tracking_reference",
        "customer_description",
        "packaging_image",
        "contents_image",
        "proof_of_value_document",
    ],
)
def test_claim_input_rejects_blank_required_values(field: str) -> None:
    data = valid_claim_data()
    data[field] = "   "

    with pytest.raises(ValidationError):
        ClaimInput.model_validate(data)


def test_claim_input_rejects_missing_fields() -> None:
    data = valid_claim_data()
    del data["contents_image"]

    with pytest.raises(ValidationError):
        ClaimInput.model_validate(data)


def test_claim_assessment_validates_confidence_and_action() -> None:
    assessment = ClaimAssessment(
        extracted_evidence={"item": "ceramic mug", "value": None},
        evidence_consistency_findings=["Photo appears consistent with the description."],
        missing_information=[],
        policy_references=["P-03", "P-04", "P-05"],
        confidence=0.85,
        recommended_next_action=RecommendedAction.HUMAN_REVIEW,
        human_review_required=True,
    )

    assert assessment.confidence == 0.85
    assert assessment.recommended_next_action is RecommendedAction.HUMAN_REVIEW


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_claim_assessment_rejects_confidence_out_of_range(confidence: float) -> None:
    with pytest.raises(ValidationError):
        ClaimAssessment(
            extracted_evidence={},
            evidence_consistency_findings=[],
            missing_information=[],
            policy_references=[],
            confidence=confidence,
            recommended_next_action=RecommendedAction.REQUEST_INFORMATION,
            human_review_required=False,
        )
