"""Compare model output against a hand-labeled golden set (data/golden.json).

The golden labels were written by reading each transcript before looking at the
model output, to avoid anchoring. Categorical fields are scored by exact match;
treatments by set precision/recall on canonical names. Disagreements are printed
because that is where the signal is.
"""

from __future__ import annotations

import json
from pathlib import Path

from schema import PatientRecord

GOLDEN_PATH = Path(__file__).parent.parent / "data" / "golden.json"
RECORDS_PATH = Path(__file__).parent.parent / "output" / "records.json"

CATEGORICAL = ["biologic_status", "biologic_status_field", "journey_status", "biologic_barrier"]


def load() -> tuple[list[dict], dict[str, PatientRecord]]:
    golden = json.loads(GOLDEN_PATH.read_text())
    records = {r["patient_id"]: PatientRecord.model_validate(r)
               for r in json.loads(RECORDS_PATH.read_text())}
    return golden, records


def field_value(rec: PatientRecord, field: str):
    val = getattr(rec, field)
    return val.value if hasattr(val, "value") else val


def score(golden: list[dict], records: dict[str, PatientRecord]) -> dict:
    """Return per-field hits, treatment set metrics, and disagreements."""
    hits = {f: 0 for f in CATEGORICAL}
    total = 0
    disagreements: list[str] = []
    tp = fp = fn = 0

    for g in golden:
        rec = records.get(g["patient_id"])
        if rec is None:
            continue
        total += 1
        for f in CATEGORICAL:
            got, want = field_value(rec, f), g[f]
            if got == want:
                hits[f] += 1
            else:
                disagreements.append(f"{g['patient_id']:5} {f:24} golden={want!s:22} model={got!s}")
        gold_drugs = set(g["treatment_canonicals"])
        model_drugs = {t.canonical for t in rec.treatments if t.canonical}
        tp += len(gold_drugs & model_drugs)
        fp += len(model_drugs - gold_drugs)
        fn += len(gold_drugs - model_drugs)

    return {
        "total": total,
        "hits": hits,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "disagreements": disagreements,
    }


def main() -> None:
    golden, records = load()
    s = score(golden, records)
    print(f"Golden set: {s['total']} patients\n")
    print("Per-field agreement (exact match):")
    for f in CATEGORICAL:
        print(f"  {f:24} {s['hits'][f]}/{s['total']} ({100*s['hits'][f]/s['total']:.0f}%)")
    print(f"\nTreatment canonicals (pooled): precision {s['precision']:.2f}, "
          f"recall {s['recall']:.2f} (tp={s['tp']} fp={s['fp']} fn={s['fn']})")
    print("\nDisagreements:")
    for d in s["disagreements"]:
        print("  " + d)


if __name__ == "__main__":
    main()
