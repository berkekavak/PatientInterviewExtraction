"""Schema validation against a sample LLM response (no live LLM call)."""

import pytest
from pydantic import ValidationError

from schema import PatientRecord


def sample_llm_response() -> dict:
    return {
        "patient_id": "P001",
        "journey_status": "complete",
        "journey_evidence": "narrative reaches a settled state on Humira",
        "biologic_status": "on_biologic",
        "biologic_status_field": "extracted",
        "biologic_evidence": "she suggested Humira ... it's been a lifesaver",
        "biologic_barrier": None,
        "biologic_barrier_detail": None,
        "treatments": [
            {
                "raw_mention": "mesalamine",
                "outcome": "ineffective",
                "reason_stopped": "didn't help much",
                "evidence": "We started with mesalamine, but it didn't help much.",
            },
            {
                "raw_mention": "Humira",
                "outcome": "ongoing",
                "reason_stopped": None,
                "evidence": "Finally, she suggested Humira, which is a biologic.",
            },
        ],
        "referral_steps": ["GP", "gastroenterologist"],
        "referral_field": "extracted",
        "age": 34,
        "occupation": "marketing manager",
    }


def test_valid_llm_response_parses() -> None:
    record = PatientRecord.model_validate(sample_llm_response())
    assert record.patient_id == "P001"
    assert record.biologic_status.value == "on_biologic"
    assert len(record.treatments) == 2
    # Dictionary-filled fields stay null until the normalization step.
    assert record.treatments[0].canonical is None
    assert record.treatments[0].matched_by is None


def test_invalid_enum_value_rejected() -> None:
    bad = sample_llm_response()
    bad["journey_status"] = "Completed"
    with pytest.raises(ValidationError):
        PatientRecord.model_validate(bad)


def test_treatment_missing_evidence_rejected() -> None:
    bad = sample_llm_response()
    del bad["treatments"][0]["evidence"]
    with pytest.raises(ValidationError):
        PatientRecord.model_validate(bad)
