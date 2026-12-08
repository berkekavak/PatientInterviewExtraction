"""Ablation: how much does the deterministic dictionary add over LLM self-classification?

Version A (pipeline): LLM extracts the drug mention, the dictionary assigns drug_class.
Version B (this script): the LLM classifies the same mentions itself.

The dictionary is ground truth for in-table drugs (adalimumab is unambiguously a
biologic), so B's agreement with it measures the class errors A prevents. This is
the 'consistency check' evaluation: same signal, two independent routes.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import litellm
from pydantic import BaseModel

from drug_dictionary import normalize_drug
from pipeline import MODEL

RECORDS_PATH = Path(__file__).parent.parent / "output" / "records.json"
OUT_PATH = Path(__file__).parent.parent / "output" / "dictionary_ablation.json"

CLASSES = ["aminosalicylate", "corticosteroid", "immunomodulator", "biologic", "jak_inhibitor", "other"]


class Classification(BaseModel):
    drug_class: str


def llm_classify(mention: str) -> str:
    resp = litellm.completion(
        model=MODEL,
        messages=[
            {"role": "system", "content":
             f"Classify the drug into exactly one IBD treatment class: {', '.join(CLASSES)}."},
            {"role": "user", "content": mention},
        ],
        response_format=Classification,
        temperature=0,
    )
    return Classification.model_validate_json(resp.choices[0].message.content).drug_class


def run() -> None:
    records = json.loads(RECORDS_PATH.read_text())
    # Unique mentions the dictionary resolved -> {mention: true_class}
    truth: dict[str, str] = {}
    for r in records:
        for t in r["treatments"]:
            if t.get("matched_by") == "dictionary" and t.get("canonical"):
                truth[t["raw_mention"].strip().lower()] = normalize_drug(t["raw_mention"])["class"]

    rows, agree = [], 0
    for mention, true_class in sorted(truth.items()):
        pred = llm_classify(mention)
        ok = pred == true_class
        agree += ok
        rows.append({"mention": mention, "dictionary": true_class, "llm": pred, "match": ok})

    n = len(truth)
    summary = {
        "unique_in_dictionary_mentions": n,
        "llm_agreement": f"{agree}/{n} ({100*agree/n:.0f}%)",
        "dictionary_accuracy": f"{n}/{n} (100% by construction)",
        "class_errors_prevented": n - agree,
        "disagreements": [r for r in rows if not r["match"]],
    }
    OUT_PATH.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"Unique in-dictionary drugs: {n}")
    print(f"LLM self-classification agreement with dictionary: {agree}/{n} ({100*agree/n:.0f}%)")
    print(f"Class errors the dictionary prevents: {n - agree}")
    if summary["disagreements"]:
        print("\nWhere the LLM disagreed with the dictionary:")
        for d in summary["disagreements"]:
            print(f"  {d['mention']:20} dict={d['dictionary']:16} llm={d['llm']}")


if __name__ == "__main__":
    run()
