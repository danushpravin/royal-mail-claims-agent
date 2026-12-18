"""Extract claim facts and proof-of-value details with Gemini."""

import base64
import logging
import mimetypes
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pypdf import PdfReader

from app.llm import get_gemini_chat_model
from app.schemas.claim import ClaimInput
from app.schemas.evidence import ClaimType, ExtractedEvidence
from app.state import ClaimAssessmentState

logger = logging.getLogger(__name__)
_TEXT_SUFFIXES = {".txt", ".md", ".csv"}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _document_content(path: Path) -> str | dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Proof-of-value document not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages).strip()
        if not text:
            raise ValueError("Proof-of-value PDF contains no extractable text")
        return text
    if suffix in _TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8")
    if suffix in _IMAGE_SUFFIXES:
        mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}}
    raise ValueError(f"Unsupported proof-of-value document type: {suffix or '(no extension)'}")


def extract_claim(state: ClaimAssessmentState) -> dict[str, Any]:
    """Return only model-extracted facts; record failures without filling evidence."""
    try:
        claim = state.get("claim")
        if claim is None:
            raise ValueError("Claim input is missing")
        if not isinstance(claim, ClaimInput):
            claim = ClaimInput.model_validate(claim)

        document = None
        if claim.proof_of_value_document:
            document_path = Path(claim.proof_of_value_document)
            if document_path.is_file():
                document = _document_content(document_path)

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Extract only facts explicitly supported by the customer description "
                    "and any supplied proof-of-value receipt. Classify the primary complaint as "
                    "'damaged_parcel' when the parcel arrived damaged, or "
                    "'late_or_not_received' when it is delayed or has not arrived. "
                    "Use null for an unclear claim type or unknown item/value/posting "
                    "details. Do not infer proof of posting from a tracking reference. "
                    "Late or not-received claims do not need a purchase receipt or damage "
                    "photos. Damaged-parcel claims need value and photo evidence. "
                    "A supplied receipt is claimant-provided and its authenticity is not "
                    "verified; only extract its visible contents. "
                    f"\nClaim reference: {claim.claim_reference}"
                    f"\nTracking reference: {claim.tracking_reference}"
                    f"\nCustomer description: {claim.customer_description}"
                    f"\nProof-of-value document supplied: {document is not None}"
                ),
            }
        ]
        if isinstance(document, str):
            content.append({"type": "text", "text": document})
        elif document is not None:
            content.append(document)

        structured_model = get_gemini_chat_model().with_structured_output(ExtractedEvidence)
        result = structured_model.invoke(
            [
                SystemMessage(content="You extract claim evidence conservatively."),
                HumanMessage(content=content),
            ]
        )
        evidence = ExtractedEvidence.model_validate(result)
        if evidence.claim_type is ClaimType.DAMAGED_PARCEL:
            missing = list(evidence.missing_information)
            if document is None and not any("proof of value" in item.lower() for item in missing):
                missing.append("Provide a purchase receipt showing the damaged item's value.")
            elif document is not None and not evidence.claimed_value:
                missing.append("Provide readable proof of value showing the item's purchase amount.")
            evidence = evidence.model_copy(update={"missing_information": list(dict.fromkeys(missing))})
        return {"extracted_evidence": evidence}
    except Exception as exc:
        logger.exception("Claim evidence extraction failed")
        errors = list(state.get("errors", []))
        errors.append(f"Claim evidence extraction failed: {type(exc).__name__}")
        return {"extracted_evidence": None, "errors": errors}
