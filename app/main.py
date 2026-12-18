"""Application entry point and environment configuration."""

import os

from dotenv import load_dotenv

load_dotenv()

APP_ENV = os.getenv("APP_ENV", "development")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")


def main() -> None:
    """Report configuration without starting a claim assessment."""
    print(
        f"ClaimEvidence AI ready ({APP_ENV}); upload directory: {UPLOAD_DIR}. "
        "Use app.graph.build_claim_graph() to run an assessment."
    )


if __name__ == "__main__":
    main()
