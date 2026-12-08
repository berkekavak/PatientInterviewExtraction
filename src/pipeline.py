"""Runs the extraction: read transcripts, call the LLM, validate, normalize drugs,
write output/records.json. Resumable (skips patients already in records.json) and
records failures to output/failures.json instead of swallowing them.
"""

from __future__ import annotations
from pathlib import Path
from schema import Interview, PatientRecord, BiologicStatus, FieldStatus, JourneyStatus
from dotenv import load_dotenv
from drug_dictionary import normalize_drug

import litellm
import json
import time

MODEL = "gemini/gemini-3.5-flash"   # pinned GA model for reproducibility

SYSTEM_PROMPT = """You are a careful medical-interview extraction engine.
Extract a structured record from the patient transcript below.

Rules:
- Use ONLY what the transcript says; never invent facts.
- Distinguish carefully: not_mentioned (topic never came up) vs explicitly_denied
  (patient said no) vs truncated (interview cut off before we could find out).
- A journey is truncated_churn if it ends mid-story: trailing off,
  "that's all I remember", unresolved next steps.
- Include treatments that were only discussed but never started (outcome=discussed_only).
- Copy evidence snippets verbatim from the transcript.
- Leave canonical, drug_class and matched_by as null.
- Create one treatment record per drug; never combine two drugs in one record (e.g. "X or Y")."""


load_dotenv()
DATA_PATH = Path(__file__).parent.parent / "data" / "interviews.json"


def load_interviews(path: Path = DATA_PATH) -> list[Interview]:
    with open(path) as f:
        data = json.load(f)
    return [Interview.model_validate(record) for record in data]


def extract_one(interview: Interview, model: str = MODEL) -> PatientRecord:
    # Ollama defaults to a small context window; the prompt + schema-constrained
    # JSON output need more, and silent truncation would corrupt the record.
    extra = {"num_ctx": 8192} if model.startswith("ollama") else {}
    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"patient_id:{interview.patient_id}\n\nTRANSCRIPT:\n{interview.interview_transcript}"},
        ],
        response_format=PatientRecord,
        temperature=0,
        **extra,
    )
    raw = response.choices[0].message.content
    if not raw:
        raise ValueError(f"empty LLM response for {interview.patient_id}")
    record = PatientRecord.model_validate_json(raw)
    record.patient_id = interview.patient_id
    record.extraction_model = model.split("/")[-1]
    return record


def normalize_record(record: PatientRecord, transcript: str = "") -> PatientRecord:
    for t in record.treatments:
        match = normalize_drug(t.raw_mention)
        if match:
            t.canonical = match["canonical"]
            t.drug_class = match["class"]
            t.matched_by = match["matched_by"]  # "dictionary" or "dictionary_token"
        else:
            t.matched_by = "unmatched"

    # Cross-check for one specific inconsistency: a confident "not on a biologic" that has
    # no supporting evidence, on an interview that clearly cut off before biologics came up.
    # We require two independent truncation signals to agree (the model's churn flag AND the
    # transcript trailing off with "..."), so a stylistic ellipsis on a complete story never
    # triggers it. It only ever turns an unsupported certainty into an honest "unknown".
    interview_cut_off = (record.journey_status == JourneyStatus.truncated_churn
                         and transcript.rstrip().endswith("..."))
    if (interview_cut_off
            and record.biologic_status == BiologicStatus.not_on_biologic
            and not record.biologic_evidence):
        record.biologic_status = BiologicStatus.unknown
        record.biologic_status_field = FieldStatus.truncated

    return record


def run_all(interviews: list[Interview], done_ids: set[str] | None = None) -> tuple[list[PatientRecord], list[dict]]:
    done_ids = done_ids or set()
    records: list[PatientRecord] = []
    failures: list[dict] = []
    for i, iv in enumerate(interviews):
        if iv.patient_id in done_ids:
            continue
        for attempt in range(3):
            try:
                records.append(normalize_record(extract_one(iv), iv.interview_transcript))
                break
            except Exception as e:
                if attempt == 2:
                    failures.append({"patient_id": iv.patient_id, "error": f"{type(e).__name__}: {e}"})
                else:
                    time.sleep(10)  # transient 503 / momentary 429
        print(f"[{i+1}/{len(interviews)}] {iv.patient_id} ok={len(records)} fail={len(failures)}")
        time.sleep(1)
    return records, failures


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "output"
    out.mkdir(exist_ok=True)
    records_path = out / "records.json"

    existing: list[dict] = json.loads(records_path.read_text()) if records_path.exists() else []
    done_ids = {r["patient_id"] for r in existing}
    print(f"{len(done_ids)} already extracted, skipping.")

    records, failures = run_all(load_interviews(), done_ids=done_ids)

    all_records = existing + [r.model_dump(mode="json") for r in records]
    records_path.write_text(json.dumps(all_records, indent=2))
    (out / "failures.json").write_text(json.dumps(failures, indent=2))
    print(f"Done: {len(all_records)} records, {len(failures)} new failures")
