"""Retrieve relevant synthetic-policy sections through FAISS."""

import logging
import re
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from app.llm import get_gemini_api_key
from app.schemas.claim import ClaimInput
from app.schemas.evidence import (
    ExtractedEvidence,
    ImageFindings,
    PolicyReference,
    TrackingInformation,
)
from app.state import ClaimAssessmentState

logger = logging.getLogger(__name__)
POLICY_PATH = Path(__file__).resolve().parents[2] / "policies" / "synthetic_claim_policy.md"


def retrieve_policy(state: ClaimAssessmentState) -> dict[str, Any]:
    """Index the local policy and return sections relevant to the available evidence."""
    try:
        if not POLICY_PATH.is_file():
            raise FileNotFoundError(f"Synthetic policy document not found: {POLICY_PATH}")
        policy_text = POLICY_PATH.read_text(encoding="utf-8")
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("##", "section")],
            strip_headers=False,
        )
        documents = splitter.split_text(policy_text)
        documents = [document for document in documents if document.metadata.get("section")]
        if not documents:
            raise ValueError("Synthetic policy document contains no section headings")

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=get_gemini_api_key(),
        )
        store = FAISS.from_documents(documents, embeddings)

        query_parts: list[str] = []
        claim = state.get("claim")
        if claim is not None:
            if not isinstance(claim, ClaimInput):
                claim = ClaimInput.model_validate(claim)
            query_parts.append(claim.customer_description)
            query_parts.append(f"Tracking reference: {claim.tracking_reference}")
        evidence = state.get("extracted_evidence")
        if isinstance(evidence, ExtractedEvidence):
            query_parts.extend(
                item for item in evidence.model_dump(exclude_none=True).values() if isinstance(item, str)
            )
        images = state.get("image_findings")
        if isinstance(images, ImageFindings):
            query_parts.extend(images.packaging_observations)
            query_parts.extend(images.contents_observations)
        tracking = state.get("tracking_information")
        if isinstance(tracking, TrackingInformation):
            query_parts.append(f"Tracking status: {tracking.posting_status}")
            query_parts.extend(event.event_type for event in tracking.events)
        query = "\n".join(query_parts) or "claim evidence posting value packaging contents consistency"

        matches = store.similarity_search(query, k=min(6, len(documents)))
        references: list[PolicyReference] = []
        for document in matches:
            heading = str(document.metadata["section"])
            section_match = re.match(r"(P-\d+)", heading)
            if section_match:
                references.append(
                    PolicyReference(
                        section_id=section_match.group(1),
                        content=document.page_content,
                    )
                )
        return {"retrieved_policies": references}
    except Exception as exc:
        logger.exception("Synthetic policy retrieval failed")
        errors = list(state.get("errors", []))
        errors.append(f"Synthetic policy retrieval failed: {type(exc).__name__}")
        return {"retrieved_policies": [], "errors": errors}
