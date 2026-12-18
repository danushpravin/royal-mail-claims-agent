"""Verify a claim's tracking reference against the local synthetic database."""

import logging
from typing import Any

from app.database.tracking_db import lookup_tracking
from app.schemas.claim import ClaimInput
from app.schemas.evidence import TrackingInformation
from app.state import ClaimAssessmentState

logger = logging.getLogger(__name__)


def verify_tracking(state: ClaimAssessmentState) -> dict[str, Any]:
    """Add the matching tracking record, or record that the reference was not found."""
    try:
        claim = state.get("claim")
        if claim is None:
            raise ValueError("Claim input is missing")
        if not isinstance(claim, ClaimInput):
            claim = ClaimInput.model_validate(claim)

        record = lookup_tracking(claim.tracking_reference)
        if record is None:
            return {
                "tracking_information": TrackingInformation(
                    tracking_reference=claim.tracking_reference,
                    found=False,
                )
            }
        return {
            "tracking_information": TrackingInformation.model_validate(
                {"found": True, **record}
            )
        }
    except Exception as exc:
        logger.exception("Tracking verification failed")
        errors = list(state.get("errors", []))
        errors.append(f"Tracking verification failed: {type(exc).__name__}")
        return {"tracking_information": None, "errors": errors}
