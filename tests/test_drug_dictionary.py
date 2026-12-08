from drug_dictionary import normalize_drug


def test_brand_maps_to_canonical() -> None:
    result = normalize_drug("Humira")
    assert result is not None
    assert result["canonical"] == "adalimumab"
    assert result["class"] == "biologic"
    assert result["matched_by"] == "dictionary"


def test_lookup_is_case_and_whitespace_insensitive() -> None:
    assert normalize_drug("PENTASA")["canonical"] == "mesalamine"
    assert normalize_drug("  remicade ")["canonical"] == "infliximab"


def test_unknown_drug_returns_none() -> None:
    assert normalize_drug("aspirin") is None
    assert normalize_drug("") is None
