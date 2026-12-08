"""Pydantic models the LLM populates. Field descriptions are sent to Gemini as the
output schema, so they double as prompt instructions (esp. the uncertainty rules).
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Interview(BaseModel):
    patient_id: str
    interview_transcript: str


class FieldStatus(str, Enum):
    """Why a field is (or isn't) known — keeps the three 'absent' states apart."""

    extracted = "extracted"
    not_mentioned = "not_mentioned"
    explicitly_denied = "explicitly_denied"
    truncated = "truncated"  # interview cut off before we could find out (churn)


class JourneyStatus(str, Enum):
    complete = "complete"
    truncated_churn = "truncated_churn"


class BiologicStatus(str, Enum):
    on_biologic = "on_biologic"
    discussed_not_started = "discussed_not_started"
    not_on_biologic = "not_on_biologic"
    unknown = "unknown"


class BiologicBarrier(str, Enum):
    doctor_choice = "doctor_choice"
    patient_fear = "patient_fear"
    cost = "cost"
    insurance_access = "insurance_access"
    other = "other"


class TreatmentOutcome(str, Enum):
    ongoing = "ongoing"
    effective = "effective"
    ineffective = "ineffective"
    adverse_reaction = "adverse_reaction"
    discussed_only = "discussed_only"
    unknown = "unknown"


class TreatmentRecord(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    raw_mention: str = Field(
        description="Drug or treatment exactly as the patient said it, e.g. 'Humira', 'some pills'."
    )
    outcome: TreatmentOutcome = Field(
        description="What happened with this treatment according to the patient."
    )
    reason_stopped: str | None = Field(
        default=None,
        description="Why the treatment was stopped, in the patient's words. Null if not stopped or not said.",
    )
    evidence: str = Field(
        description="Verbatim snippet from the transcript supporting this treatment record."
    )
    # Filled in by the normalization step, not the LLM.
    canonical: str | None = Field(default=None, description="Leave null.")
    drug_class: str | None = Field(default=None, description="Leave null.")
    matched_by: str | None = Field(default=None, description="Leave null.")


class PatientRecord(BaseModel):
    patient_id: str

    journey_status: JourneyStatus = Field(
        description=(
            "complete if the narrative reaches a settled state; truncated_churn if it cuts off "
            "mid-journey (e.g. trailing off, 'that's all I remember', unresolved next steps)."
        )
    )
    journey_evidence: str = Field(
        description="Snippet or rationale for the journey_status decision."
    )

    biologic_status: BiologicStatus
    biologic_status_field: FieldStatus = Field(
        description=(
            "How we know: extracted (stated), not_mentioned (topic never came up), "
            "explicitly_denied (patient said no biologic), truncated (interview cut off before this)."
        )
    )
    biologic_evidence: str | None = Field(
        default=None, description="Verbatim snippet supporting biologic_status. Null if none."
    )
    biologic_barrier: BiologicBarrier | None = Field(
        default=None,
        description="Only if not on a biologic and a reason is given/implied; else null.",
    )
    biologic_barrier_detail: str | None = Field(
        default=None, description="Free-text nuance for the barrier, in the patient's words."
    )

    treatments: list[TreatmentRecord] = Field(
        default_factory=list,
        description="Every treatment tried or discussed, in narrative order. Include vague ones ('some pills').",
    )

    referral_steps: list[str] = Field(
        default_factory=list,
        description="Care-path steps in order, e.g. ['GP', 'gastroenterologist']. Empty if none described.",
    )
    referral_field: FieldStatus = Field(
        description="Status of the referral information (extracted / not_mentioned / truncated)."
    )

    age: int | None = Field(default=None, description="Age in years if stated, else null.")
    occupation: str | None = Field(default=None, description="Occupation if stated, else null.")

    # Filled in by the pipeline, not the LLM.
    extraction_model: str | None = Field(default=None, description="Leave null.")
