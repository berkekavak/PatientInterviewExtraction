"""Maps a raw drug mention to a canonical name and drug class via data/drug_dict.json.

The drug class ("is this a biologic?") drives the business answers, so it comes
from a curated table rather than the model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DICT_PATH = Path(__file__).parent.parent / "data" / "drug_dict.json"

with open(DICT_PATH) as f:
    DRUG_DICT: dict[str, dict] = json.load(f)

ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, meta in DRUG_DICT.items()
    for alias in meta["aliases"]
}

# Single-word aliases we can safely match as a standalone token inside a longer
# mention (e.g. "high-dose prednisone"). Multi-word aliases are excluded to avoid
# spurious partial hits.
_TOKEN_ALIASES = {a: c for a, c in ALIAS_TO_CANONICAL.items() if " " not in a and len(a) > 3}


def _result(canonical: str, matched_by: str) -> dict:
    meta = DRUG_DICT[canonical]
    out = {"canonical": canonical, "class": meta["class"], "matched_by": matched_by}
    if "mechanism" in meta:
        out["mechanism"] = meta["mechanism"]
    return out


def normalize_drug(raw_mention: str) -> dict | None:
    """Map a mention to canonical/class, or None if unknown.

    Tries exact match first, then a token match so descriptive wrappers like
    'high-dose prednisone' still resolve to the drug.
    """
    key = raw_mention.strip().lower()
    if key in ALIAS_TO_CANONICAL:
        return _result(ALIAS_TO_CANONICAL[key], "dictionary")
    tokens = set(re.findall(r"[a-z0-9]+", key))
    for alias, canonical in _TOKEN_ALIASES.items():
        if alias in tokens:
            return _result(canonical, "dictionary_token")
    return None


if __name__ == "__main__":
    for mention in ["Humira", "azathioprine", "PENTASA", "aspirin"]:
        print(f"{mention!r:15} -> {normalize_drug(mention)}")
