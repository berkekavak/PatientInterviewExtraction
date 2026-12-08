"""Enrichment pass: extract each patient's other conditions besides Crohn's.

Kept separate from the main pipeline (like diagnosis timing). Comorbidities are
the causal texture behind the doctor/contraindication barrier — a COPD or cancer
history is *why* a doctor won't prescribe a biologic. The contraindication flag
lets the worklist exclude patients who aren't an addressable target at all.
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
OUT_PATH = Path(__file__).parent.parent / "output" / "comorbidities.json"

PROMPT = """From the transcript, extract the patient's OTHER diagnosed conditions besides Crohn's
(e.g. diabetes, COPD, cancer, arthritis, anxiety, PCOS). Use short canonical names.
Set biologic_contraindication to true ONLY if the transcript says a doctor is avoiding,
blocking, or worried about biologics because of a medical condition (e.g. infection risk
with COPD). Otherwise false."""


class Comorbidities(BaseModel):
    comorbidities: list[str] = Field(default_factory=list, description="Other conditions besides Crohn's.")
    biologic_contraindication: bool = Field(description="True only if a medical condition blocks biologics per the transcript.")


def extract(transcript: str) -> dict:
    resp = litellm.completion(
        model=MODEL,
        messages=[{"role": "system", "content": PROMPT},
                  {"role": "user", "content": transcript}],
        response_format=Comorbidities,
        temperature=0,
    )
    return Comorbidities.model_validate_json(resp.choices[0].message.content).model_dump()


def run() -> None:
    out = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    for iv in load_interviews():
        if iv.patient_id in out:
            continue
        for attempt in range(3):
            try:
                out[iv.patient_id] = extract(iv.interview_transcript)
                break
            except Exception:
                if attempt == 2:
                    out[iv.patient_id] = {"comorbidities": [], "biologic_contraindication": False}
                else:
                    time.sleep(10)
        OUT_PATH.write_text(json.dumps(out, indent=2))
        print(f"{iv.patient_id}: {out[iv.patient_id]}")
    print(f"Done: {len(out)} patients")


if __name__ == "__main__":
    run()
