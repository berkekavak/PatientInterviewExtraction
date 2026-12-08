"""Tests for the pipeline's own logic (not the LLM): the deterministic churn
consistency rule, the drug-dictionary integration, and the error handling that
records failures instead of crashing. This is where a silent regression would be
most costly."""

import pipeline
from pipeline import normalize_record, run_all
from schema import BiologicStatus, FieldStatus, Interview, PatientRecord


def churned_record(**over) -> PatientRecord:
    """A patient flagged as truncated, with a confident but unsupported
    'not on a biologic' answer: the exact shape the consistency rule targets."""
    data = {
        "patient_id": "PTEST",
        "journey_status": "truncated_churn",
        "journey_evidence": "interview cuts off mid sentence",
        "biologic_status": "not_on_biologic",
        "biologic_status_field": "not_mentioned",
        "referral_field": "not_mentioned",
    }
    data.update(over)
    return PatientRecord.model_validate(data)


def test_churn_rule_corrects_unsupported_negative_when_interview_truncated() -> None:
    record = churned_record()
    normalize_record(record, "and then the line just trails off...")
    assert record.biologic_status == BiologicStatus.unknown
    assert record.biologic_status_field == FieldStatus.truncated


def test_churn_rule_needs_the_transcript_ellipsis() -> None:
    # Model flagged churn, but the transcript ends cleanly: one signal only, no override.
    record = churned_record()
    normalize_record(record, "the interview ends with a full stop.")
    assert record.biologic_status == BiologicStatus.not_on_biologic


def test_churn_rule_does_not_override_when_evidence_exists() -> None:
    # A supported 'not on a biologic' (the patient said so) is left untouched.
    record = churned_record(biologic_evidence="I decided against biologics")
    normalize_record(record, "trails off...")
    assert record.biologic_status == BiologicStatus.not_on_biologic


def test_normalize_record_fills_drug_class_from_dictionary() -> None:
    record = churned_record(treatments=[{
        "raw_mention": "Humira",
        "outcome": "ongoing",
        "evidence": "been on Humira for years",
    }])
    normalize_record(record, "")
    treatment = record.treatments[0]
    assert treatment.canonical == "adalimumab"
    assert treatment.drug_class == "biologic"
    assert treatment.matched_by == "dictionary"


def test_run_all_records_failure_instead_of_crashing(monkeypatch) -> None:
    # When the LLM call fails for a patient, run_all should retry, then record the
    # failure with its patient_id and keep going, never raising. The README leans on
    # this, so it is worth a test rather than a happy-path assumption.
    def always_fails(interview, model=pipeline.MODEL):
        raise ValueError("simulated empty LLM response")

    monkeypatch.setattr(pipeline, "extract_one", always_fails)
    monkeypatch.setattr(pipeline.time, "sleep", lambda _seconds: None)  # skip retry backoff

    interviews = [Interview(patient_id="P999", interview_transcript="cut off...")]
    records, failures = run_all(interviews)

    assert records == []
    assert len(failures) == 1
    assert failures[0]["patient_id"] == "P999"
    assert "ValueError" in failures[0]["error"]
