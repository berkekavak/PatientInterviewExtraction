"""Enrichment pass: extract time-since-diagnosis per patient.

Kept separate from the main pipeline. A regex can't do this — it confuses a
patient's age ("33 years old") with disease duration ("diagnosed 4 months ago"),
which is exactly the interpretive call the LLM is for. Used to test whether the
short/churned transcripts are the newly-diagnosed ones (notebook Part 3).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import litellm
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from pipeline import MODEL, load_interviews

load_dotenv()
OUT_PATH = Path(__file__).parent.parent / "output" / "diagnosis_timing.json"

PROMPT = """From the transcript, extract how long ago the patient was diagnosed with Crohn's.
Do NOT confuse the patient's age with the time since diagnosis.
Return years_since_diagnosis as a number (e.g. 0.33 for four months), or null if not stated."""


class Timing(BaseModel):
    years_since_diagnosis: float | None = Field(description="Years since Crohn's diagnosis, or null.")


def extract_timing(transcript: str) -> float | None:
    resp = litellm.completion(
        model=MODEL,
        messages=[{"role": "system", "content": PROMPT},
                  {"role": "user", "content": transcript}],
        response_format=Timing,
        temperature=0,
    )
    return Timing.model_validate_json(resp.choices[0].message.content).years_since_diagnosis


def run() -> None:
    out = {}
    if OUT_PATH.exists():
        out = json.loads(OUT_PATH.read_text())
    for iv in load_interviews():
        if iv.patient_id in out:
            continue
        for attempt in range(3):
            try:
                out[iv.patient_id] = extract_timing(iv.interview_transcript)
                break
            except Exception:
                if attempt == 2:
                    out[iv.patient_id] = None
                else:
                    time.sleep(10)
        OUT_PATH.write_text(json.dumps(out, indent=2))
        print(f"{iv.patient_id}: {out[iv.patient_id]}")
    print(f"Done: {len(out)} patients")


if __name__ == "__main__":
    run()
