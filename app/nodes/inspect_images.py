"""Inspect packaging and contents images with Gemini."""

import base64
import logging
import mimetypes
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import get_gemini_chat_model
from app.schemas.claim import ClaimInput
from app.schemas.evidence import ImageFindings
from app.state import ClaimAssessmentState

logger = logging.getLogger(__name__)
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _image_part(path_value: str) -> dict[str, Any]:
    path = Path(path_value)
    if path.suffix.lower() not in _IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image type: {path.suffix or '(no extension)'}")
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
    }


def inspect_images(state: ClaimAssessmentState) -> dict[str, Any]:
    """Observe the two supplied photos without claiming unseen details."""
    try:
        claim = state.get("claim")
        if claim is None:
            raise ValueError("Claim input is missing")
        if not isinstance(claim, ClaimInput):
            claim = ClaimInput.model_validate(claim)

        missing_images = []
        for field, path in (
            ("packaging image", claim.packaging_image),
            ("contents image", claim.contents_image),
        ):
            if not path or not Path(path).is_file():
                missing_images.append(field)
        if missing_images:
            return {"image_findings": ImageFindings(missing_images=missing_images)}

        content = [
            {
                "type": "text",
                "text": (
                    "Describe only visible packaging and contents conditions. "
                    "Do not infer the cause or timing of damage. Compare visible "
                    "damage with this customer description and use null when unclear: "
                    f"{claim.customer_description}"
                ),
            },
            {"type": "text", "text": "Packaging photograph:"},
            _image_part(claim.packaging_image),
            {"type": "text", "text": "Contents photograph:"},
            _image_part(claim.contents_image),
        ]
        structured_model = get_gemini_chat_model().with_structured_output(ImageFindings)
        result = structured_model.invoke(
            [
                SystemMessage(content="You inspect claim photographs conservatively."),
                HumanMessage(content=content),
            ]
        )
        return {"image_findings": ImageFindings.model_validate(result)}
    except Exception as exc:
        logger.exception("Claim image inspection failed")
        errors = list(state.get("errors", []))
        errors.append(f"Claim image inspection failed: {type(exc).__name__}")
        return {"image_findings": None, "errors": errors}
