from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from app.graph import build_claim_graph, route_after_assessment, route_after_tracking
from app.nodes import assess_claim as assess_module
from app.nodes import extract_claim as extract_module
from app.nodes import inspect_images as images_module
from app.nodes import retrieve_policy as policy_module
from app.nodes import verify_tracking as tracking_module
from app.schemas.claim import ClaimAssessment, ClaimInput, RecommendedAction
from app.schemas.evidence import (
    AssessmentAnalysis,
    ClaimType,
    ExtractedEvidence,
    ImageFindings,
    PolicyReference,
    TrackingInformation,
)


def make_claim(**overrides: str) -> ClaimInput:
    values = {
        "claim_reference": "CLM-SYN-001",
        "tracking_reference": "RM10001",
        "customer_description": "The parcel arrived with a crushed corner.",
        "packaging_image": "uploads/packaging.jpg",
        "contents_image": "uploads/contents.jpg",
        "proof_of_value_document": "uploads/receipt.txt",
    }
    values.update(overrides)
    return ClaimInput.model_validate(values)


class FakeStructuredRunnable:
    def __init__(self, output: object) -> None:
        self.output = output

    def invoke(self, messages: object) -> object:
        return self.output


class FakeChatModel:
    def __init__(self, output: object) -> None:
        self.output = output

    def with_structured_output(self, schema: type) -> FakeStructuredRunnable:
        return FakeStructuredRunnable(self.output)


def test_extract_claim_returns_structured_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    receipt = tmp_path / "receipt.txt"
    receipt.write_text("Ceramic mug, $24.00", encoding="utf-8")
    expected = ExtractedEvidence(
        claim_type=ClaimType.DAMAGED_PARCEL,
        item_description="Ceramic mug",
        claimed_value="$24.00",
        proof_of_value_evidence="Receipt identifies ceramic mug and purchase price.",
    )
    monkeypatch.setattr(extract_module, "get_gemini_chat_model", lambda: FakeChatModel(expected))

    result = extract_module.extract_claim(
        {"claim": make_claim(proof_of_value_document=str(receipt)), "errors": []}
    )

    assert result["extracted_evidence"] == expected
    assert "errors" not in result


def test_extract_claim_failure_records_error_without_evidence() -> None:
    result = extract_module.extract_claim({"claim": make_claim(), "errors": []})

    assert result["extracted_evidence"] is None
    assert "Claim evidence extraction failed:" in result["errors"][0]


def test_inspect_images_returns_structured_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaging = tmp_path / "packaging.jpg"
    contents = tmp_path / "contents.jpg"
    packaging.write_bytes(b"packaging image test bytes")
    contents.write_bytes(b"contents image test bytes")
    expected = ImageFindings(
        packaging_observations=["One corner is visibly crushed."],
        contents_observations=["The mug has a visible crack."],
        damage_visible=True,
    )
    monkeypatch.setattr(images_module, "get_gemini_chat_model", lambda: FakeChatModel(expected))

    result = images_module.inspect_images(
        {
            "claim": make_claim(
                packaging_image=str(packaging),
                contents_image=str(contents),
            ),
            "errors": [],
        }
    )

    assert result["image_findings"] == expected
    assert "errors" not in result


def test_inspect_images_failure_records_error_without_findings() -> None:
    result = images_module.inspect_images({"claim": make_claim(), "errors": []})

    assert result["image_findings"] is None
    assert "Claim image inspection failed:" in result["errors"][0]


def test_verify_tracking_returns_matching_record(monkeypatch: pytest.MonkeyPatch) -> None:
    record = {
        "tracking_reference": "RM10001",
        "posting_status": "accepted",
        "accepted_at": "2026-12-15 09:30",
        "origin": "London",
        "destination": "Manchester",
        "posting_verified": True,
        "events": [{"event_type": "In transit", "location": "Milton Keynes", "time": "2026-12-16 02:00"}],
    }
    monkeypatch.setattr(tracking_module, "lookup_tracking", lambda reference: record)

    result = tracking_module.verify_tracking(
        {"claim": make_claim(tracking_reference="RM10001"), "errors": []}
    )

    assert result["tracking_information"].found is True
    assert result["tracking_information"].posting_verified is True
    assert result["tracking_information"].events[0].event_type == "In transit"


def test_verify_tracking_marks_unknown_reference_without_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tracking_module, "lookup_tracking", lambda reference: None)

    result = tracking_module.verify_tracking(
        {"claim": make_claim(tracking_reference="RM-UNKNOWN"), "errors": []}
    )

    assert result["tracking_information"].found is False
    assert "errors" not in result


def test_retrieve_policy_returns_faiss_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path = tmp_path / "policy.md"
    policy_path.write_text(
        "## P-01: Proof of posting\nPosting evidence is required.\n\n"
        "## P-02: Proof of value\nA receipt is required.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(policy_module, "POLICY_PATH", policy_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    class TestEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [
                [float(len(text)), float(text.lower().count("receipt")), float(text.lower().count("posting"))]
                for text in texts
            ]

        def embed_query(self, text: str) -> list[float]:
            lowered = text.lower()
            return [float(len(text)), float(lowered.count("receipt")), float(lowered.count("posting"))]

    monkeypatch.setattr(
        policy_module,
        "GoogleGenerativeAIEmbeddings",
        lambda **kwargs: TestEmbeddings(),
    )

    result = policy_module.retrieve_policy(
        {"claim": make_claim(), "extracted_evidence": None, "image_findings": None, "errors": []}
    )

    assert [item.section_id for item in result["retrieved_policies"]] == ["P-01", "P-02"]
    assert "errors" not in result


def assessment_state(
    analysis: AssessmentAnalysis,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    monkeypatch.setattr(assess_module, "get_gemini_chat_model", lambda: FakeChatModel(analysis))
    return {
        "claim": make_claim(),
        "extracted_evidence": ExtractedEvidence(
            claim_type=ClaimType.DAMAGED_PARCEL,
            item_description="Ceramic mug",
        ),
        "image_findings": ImageFindings(
            packaging_observations=["Corner crushed"],
            contents_observations=["Mug cracked"],
            damage_visible=True,
        ),
        "retrieved_policies": [PolicyReference(section_id="P-05", content="Compare damage.")],
        "tracking_information": TrackingInformation(
            tracking_reference="RM10001",
            found=True,
            posting_status="accepted",
            posting_verified=True,
        ),
        "errors": [],
    }


@pytest.mark.parametrize(
    ("analysis", "expected_action"),
    [
        (
            AssessmentAnalysis(
                consistency_findings=["Photos appear consistent with the description."],
                missing_information=["Purchase receipt is needed."],
                requestable_information=["Provide a readable purchase receipt."],
                confidence=0.9,
                policy_references=["P-02", "P-05"],
            ),
            RecommendedAction.REQUEST_INFORMATION,
        ),
        (
            AssessmentAnalysis(
                consistency_findings=["The reported damage conflicts with the photos."],
                contradictions_detected=True,
                confidence=0.9,
                policy_references=["P-05"],
            ),
            RecommendedAction.HUMAN_REVIEW,
        ),
        (
            AssessmentAnalysis(
                consistency_findings=["No material contradiction found."],
                confidence=0.9,
                policy_references=["P-05"],
            ),
            RecommendedAction.ASSESSMENT_COMPLETE,
        ),
        (
            AssessmentAnalysis(
                consistency_findings=["Evidence is inconclusive."],
                confidence=0.4,
                policy_references=["P-06"],
            ),
            RecommendedAction.HUMAN_REVIEW,
        ),
    ],
)
def test_assess_claim_selects_safe_action(
    analysis: AssessmentAnalysis,
    expected_action: RecommendedAction,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = assess_module.assess_claim(assessment_state(analysis, monkeypatch))

    assert result["assessment"].recommended_next_action is expected_action
    assert result["assessment"].recommended_next_action in {
        RecommendedAction.REQUEST_INFORMATION,
        RecommendedAction.HUMAN_REVIEW,
        RecommendedAction.ASSESSMENT_COMPLETE,
    }
    assert route_after_assessment({"assessment": result["assessment"], "errors": []}) == expected_action.value


def test_assess_claim_routes_prior_processing_errors_to_review() -> None:
    result = assess_module.assess_claim(
        {"errors": ["Claim evidence extraction failed: RuntimeError: unavailable"]}
    )

    assert result["assessment"].recommended_next_action is RecommendedAction.HUMAN_REVIEW
    assert result["assessment"].human_review_required is True
    assert "consistency_findings" in result


def test_in_transit_late_claim_routes_to_human_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analysis = AssessmentAnalysis(
        consistency_findings=["No contradiction identified."],
        confidence=0.95,
        policy_references=["P-07"],
    )
    state = assessment_state(analysis, monkeypatch)
    state["claim"] = make_claim(customer_description="My parcel has not arrived.")
    state["extracted_evidence"] = ExtractedEvidence(
        claim_type=ClaimType.LATE_OR_NOT_RECEIVED
    )
    state["tracking_information"] = TrackingInformation(
        tracking_reference="RM10002",
        found=True,
        posting_status="accepted",
        posting_verified=True,
        events=[
            {"event_type": "In transit", "location": "Reading", "time": "2026-12-15 20:00"}
        ],
    )

    result = assess_module.assess_claim(state)

    assert result["assessment"].recommended_next_action is RecommendedAction.HUMAN_REVIEW
    assert any("no delivery event" in item for item in result["assessment"].evidence_consistency_findings)


def test_unknown_tracking_reference_requests_information(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analysis = AssessmentAnalysis(
        consistency_findings=["Tracking record not found."],
        confidence=0.95,
        policy_references=["P-01"],
    )
    state = assessment_state(analysis, monkeypatch)
    state["tracking_information"] = TrackingInformation(
        tracking_reference="RM-UNKNOWN",
        found=False,
    )

    result = assess_module.assess_claim(state)

    assert result["assessment"].recommended_next_action is RecommendedAction.REQUEST_INFORMATION
    assert result["assessment"].requestable_information


def test_assessment_generation_failure_is_recorded_and_routes_to_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenChatModel:
        def with_structured_output(self, schema: type) -> FakeStructuredRunnable:
            raise RuntimeError("model unavailable")

    monkeypatch.setattr(assess_module, "get_gemini_chat_model", BrokenChatModel)
    state = {
        "claim": make_claim(),
        "extracted_evidence": ExtractedEvidence(),
        "image_findings": ImageFindings(),
        "tracking_information": TrackingInformation(
            tracking_reference="RM10001",
            found=True,
            posting_status="accepted",
            posting_verified=True,
        ),
        "retrieved_policies": [PolicyReference(section_id="P-06", content="Review uncertain cases.")],
        "errors": [],
    }

    result = assess_module.assess_claim(state)

    assert "Claim assessment failed:" in result["errors"][0]
    assert result["assessment"].recommended_next_action is RecommendedAction.HUMAN_REVIEW


def test_graph_runs_nodes_sequentially_and_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.graph as graph_module

    order: list[str] = []
    claim = make_claim()
    final_assessment = ClaimAssessment(
        claim_type=ClaimType.DAMAGED_PARCEL,
        extracted_evidence={},
        evidence_consistency_findings=[],
        missing_information=[],
        confidence=0.9,
        policy_references=["P-05"],
        recommended_next_action=RecommendedAction.ASSESSMENT_COMPLETE,
        human_review_required=False,
    )

    def node(name: str, update: dict):
        def run(state: dict) -> dict:
            order.append(name)
            return update

        return run

    monkeypatch.setattr(
        graph_module,
        "extract_claim",
        node(
            "extract_claim",
            {"extracted_evidence": ExtractedEvidence(claim_type=ClaimType.DAMAGED_PARCEL)},
        ),
    )
    monkeypatch.setattr(
        graph_module,
        "verify_tracking",
        node(
            "verify_tracking",
            {
                "tracking_information": TrackingInformation(
                    tracking_reference="RM10001",
                    found=True,
                    posting_status="accepted",
                    posting_verified=True,
                )
            },
        ),
    )
    monkeypatch.setattr(graph_module, "inspect_images", node("inspect_images", {"image_findings": ImageFindings()}))
    monkeypatch.setattr(
        graph_module,
        "retrieve_policy",
        node("retrieve_policy", {"retrieved_policies": [PolicyReference(section_id="P-05", content="Policy")]}),
    )
    monkeypatch.setattr(
        graph_module,
        "assess_claim",
        node(
            "assess_claim",
            {"assessment": final_assessment, "consistency_findings": []},
        ),
    )

    result = build_claim_graph().invoke({"claim": claim})

    assert order == [
        "extract_claim",
        "verify_tracking",
        "inspect_images",
        "retrieve_policy",
        "assess_claim",
    ]
    assert result["assessment"] == final_assessment
    assert route_after_assessment(result) == RecommendedAction.ASSESSMENT_COMPLETE.value


def test_late_claim_graph_skips_image_inspection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.graph as graph_module

    order: list[str] = []

    def node(name: str, update: dict):
        def run(state: dict) -> dict:
            order.append(name)
            return update

        return run

    monkeypatch.setattr(
        graph_module,
        "extract_claim",
        node(
            "extract_claim",
            {
                "extracted_evidence": ExtractedEvidence(
                    claim_type=ClaimType.LATE_OR_NOT_RECEIVED
                )
            },
        ),
    )
    monkeypatch.setattr(
        graph_module,
        "verify_tracking",
        node(
            "verify_tracking",
            {
                "tracking_information": TrackingInformation(
                    tracking_reference="RM10002",
                    found=True,
                    posting_status="accepted",
                    posting_verified=True,
                )
            },
        ),
    )
    monkeypatch.setattr(
        graph_module,
        "inspect_images",
        node("inspect_images", {"image_findings": ImageFindings()}),
    )
    monkeypatch.setattr(
        graph_module,
        "retrieve_policy",
        node(
            "retrieve_policy",
            {"retrieved_policies": [PolicyReference(section_id="P-07", content="Policy")]},
        ),
    )
    monkeypatch.setattr(
        graph_module,
        "assess_claim",
        node(
            "assess_claim",
            {
                "assessment": ClaimAssessment(
                    claim_type=ClaimType.LATE_OR_NOT_RECEIVED,
                    extracted_evidence={},
                    tracking_information=TrackingInformation(
                        tracking_reference="RM10002",
                        found=True,
                        posting_status="accepted",
                        posting_verified=True,
                    ),
                    evidence_consistency_findings=[],
                    missing_information=[],
                    confidence=0.9,
                    policy_references=["P-07"],
                    recommended_next_action=RecommendedAction.HUMAN_REVIEW,
                    human_review_required=True,
                )
            },
        ),
    )

    build_claim_graph().invoke({"claim": make_claim()})

    assert order == ["extract_claim", "verify_tracking", "retrieve_policy", "assess_claim"]
    assert route_after_tracking(
        {"extracted_evidence": ExtractedEvidence(claim_type=ClaimType.LATE_OR_NOT_RECEIVED)}
    ) == "retrieve_policy"
