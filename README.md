# ClaimEvidence AI

A fictional parcel-claim assessment prototype for damaged or late/not-received
parcels. This is not an operational claims system; policy and tracking data are
synthetic. The workflow uses Gemini and LangGraph; no frontend or deployment
configuration is included.

## Project files

- `app/__init__.py` marks `app` as a Python package.
- `app/main.py` loads local environment variables and reports the configured
  application environment and upload directory.
- `app/state.py` defines `ClaimAssessmentState`, carrying the claim, extracted
  evidence, tracking result, image findings, retrieved policy sections, assessment,
  and errors between nodes.
- `app/schemas/__init__.py` exports the public claim schema types.
- `app/schemas/claim.py` defines `ClaimInput`, `ClaimAssessment`, and
  `RecommendedAction`. Claim input validates required details and evidence references.
- `app/schemas/evidence.py` defines Pydantic intermediate outputs for extraction,
  image inspection, policy retrieval, and assessment analysis. `ClaimAssessment`
  contains extracted evidence, findings, missing/requestable information, policy
  references, bounded confidence, and a non-final next action. Approval and
  decline are not available actions.
- `app/llm.py` creates Gemini chat clients using `GEMINI_API_KEY` from the process
  environment or local `.env`, with a configurable model name.
- `app/graph.py` builds and compiles the five-node LangGraph and applies
  the terminal conditional route.
- `app/nodes/extract_claim.py` extracts supported facts, classifies the issue as
  damaged or late/not-received, and reads the proof-of-value file.
- `app/nodes/verify_tracking.py` checks the submitted reference against the
  synthetic SQLite tracking database.
- `app/nodes/inspect_images.py` sends the packaging and contents photos to Gemini
  for structured visual observations.
- `app/nodes/retrieve_policy.py` chunks the local synthetic policy, indexes it in
  FAISS using Gemini embeddings, and returns relevant policy sections.
- `app/nodes/assess_claim.py` produces a structured synthesis and enforces safe
  routing; any prior or assessment-processing error yields human review.
- `app/nodes/__init__.py` marks the workflow node package.
- `app/database/tracking_db.py` provides lookups into the synthetic tracking data
  in `data/tracking.db`.
- `policies/synthetic_claim_policy.md` contains fictional evidence requirements and
  uncertainty guidance; it is not real carrier policy.
- `data/evaluation_cases.json` provides two illustrative synthetic cases. The
  referenced files are placeholders and are not included.
- `tests/test_claim_schemas.py` covers valid input, missing/blank required values,
  assessment action shape, and confidence bounds. `tests/test_claim_workflow.py`
  covers node behavior, graph order, failure handling, and terminal routing.
- `.env.example` documents runtime settings without a key. Copy it to `.env` and
  set `GEMINI_API_KEY` locally; never commit the populated file.
- `.gitignore` excludes local environment files, virtual environments, caches, and
  uploaded evidence directories.
- `requirements.txt` lists schema, workflow, Gemini, FAISS, PDF, and test dependencies.

## Data flow

Construct a validated `ClaimInput` and pass it to the compiled graph returned by
`build_claim_graph().invoke({"claim": claim})`. LangGraph executes
`extract_claim` → `verify_tracking`, then follows one of two simple paths:
damaged parcels go through `inspect_images`, while late/not-received parcels skip
image inspection. Both paths continue through `retrieve_policy` and
`assess_claim`. Extraction classifies the primary issue as `damaged_parcel` or
`late_or_not_received`. Tracking details and node results are passed forward in
`ClaimAssessmentState`; failures are recorded without inventing evidence.

An unknown tracking reference or a record without posting acceptance requests
information. A late/not-received claim with an accepted tracking record but no
delivery event goes to human review because the synthetic data has no promised
delivery dates. Contradictions, low confidence, or processing errors also require
human review. Other cases finish as `assessment_complete`; no outcome approves
or declines a claim.

Environment values are loaded from the process environment, with `.env` loaded
locally when present. `APP_ENV` defaults to `development`, `UPLOAD_DIR` defaults
to `uploads`, and `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. Gemini calls need
`GEMINI_API_KEY` (or `GOOGLE_API_KEY`); the key is never stored in source code.

## Setup and checks

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Set GEMINI_API_KEY in .env before invoking the graph
python -m pytest
python -m app.main
```
