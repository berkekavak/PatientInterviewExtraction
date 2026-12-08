"""Run extraction on all patients with several models and score each against the
golden set. Saves per-model output and a summary for the notebook.

Accuracy is measured only on the 10 golden-labeled patients; running all 50 also
gives per-model latency, failure rate, and how much the headline answers shift.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from eval import CATEGORICAL, score
from pipeline import extract_one, load_interviews, normalize_record
from schema import BiologicStatus, JourneyStatus, PatientRecord

MODELS = [
    "gemini/gemini-3.5-flash",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-2.5-flash-lite",  # older lite, included to show a weak model failing
    "ollama_chat/qwen2.5:7b",  # local open-source model (bonus), served by Ollama on the laptop GPU
]


def model_name(model: str) -> str:
    """Filesystem-safe short name ("ollama_chat/qwen2.5:7b" -> "qwen2.5-7b")."""
    return model.split("/")[-1].replace(":", "-")

OUT_DIR = Path(__file__).parent.parent / "output" / "model_comparison"
GOLDEN_PATH = Path(__file__).parent.parent / "data" / "golden.json"


def extract_all(model: str, interviews) -> tuple[dict[str, PatientRecord], int, float]:
    """Extract every interview with one model; resumes from any saved file."""
    path = OUT_DIR / f"{model_name(model)}.json"
    records: dict[str, PatientRecord] = {}
    if path.exists():
        records = {r["patient_id"]: PatientRecord.model_validate(r)
                   for r in json.loads(path.read_text())}
    failures = 0
    t0 = time.monotonic()
    for iv in interviews:
        if iv.patient_id in records:
            continue
        for attempt in range(3):
            try:
                records[iv.patient_id] = normalize_record(extract_one(iv, model=model), iv.interview_transcript)
                break
            except Exception:
                if attempt == 2:
                    failures += 1
                else:
                    time.sleep(10)
        path.write_text(json.dumps([r.model_dump(mode="json") for r in records.values()], indent=2))
    return records, failures, time.monotonic() - t0


def distribution(records: dict[str, PatientRecord]) -> dict:
    n = len(records)
    on = sum(r.biologic_status == BiologicStatus.on_biologic for r in records.values())
    churn = sum(r.journey_status == JourneyStatus.truncated_churn for r in records.values())
    return {
        "n": n,
        "on_biologic_pct": round(100 * on / n) if n else 0,
        "truncated_churn": churn,
        "barriers": dict(Counter(
            r.biologic_barrier.value for r in records.values() if r.biologic_barrier)),
    }


def run(only: list[str] | None = None) -> None:
    """Run every model in MODELS, or just those named in `only` (full litellm id
    or short name); results merge into summary.json so a partial run never
    discards the other models' entries."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    golden = json.loads(GOLDEN_PATH.read_text())
    interviews = load_interviews()

    models = [m for m in MODELS if not only or m in only or model_name(m) in only]
    summary = []
    for model in models:
        name = model_name(model)
        records, failures, elapsed = extract_all(model, interviews)
        s = score(golden, records)  # accuracy still only on the 10 labeled patients
        summary.append({
            "model": name,
            "extracted": len(records),
            "failures": failures,
            "seconds": round(elapsed, 1),
            "golden_field_accuracy": {f: f"{s['hits'][f]}/{s['total']}" for f in CATEGORICAL},
            "golden_treatment_precision": round(s["precision"], 2),
            "golden_treatment_recall": round(s["recall"], 2),
            "full_distribution": distribution(records),
            "disagreements": s["disagreements"],
        })
        d = summary[-1]["full_distribution"]
        print(f"{name}: {len(records)} extracted, {failures} fail, {elapsed:.0f}s | "
              f"on_biologic={d['on_biologic_pct']}% churn={d['truncated_churn']} | "
              + " ".join(f"{f.split('_')[-1]}={s['hits'][f]}/{s['total']}" for f in CATEGORICAL))

    path = OUT_DIR / "summary.json"
    merged = {e["model"]: e for e in json.loads(path.read_text())} if path.exists() else {}
    merged.update({e["model"]: e for e in summary})
    path.write_text(json.dumps(list(merged.values()), indent=2))
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    import sys
    run(sys.argv[1:] or None)
