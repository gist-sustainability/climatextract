"""Unit tests for unit normalization and value standardization in helpers."""

import pandas as pd
import pytest

from climatextract.helpers import (
    NormalizedUnit,
    correct_ambiguous_mt,
    normalize_units,
    standardize_values,
)


def test_dictionary_units_are_looked_up_after_stripping():
    assert normalize_units(["kt CO2e", "  ktons CO2e "]) == [
        NormalizedUnit("kt CO2e", "dictionary"),
        NormalizedUnit("kt CO2e", "dictionary"),
    ]


@pytest.mark.parametrize("raw_unit", [None, pd.NA, float("nan"),
                                      "Nothing extracted. No Regex match",
                                      "Not specified"])
def test_missing_units_give_no_unit(raw_unit):
    assert normalize_units([raw_unit]) == [NormalizedUnit(None, None)]


@pytest.mark.parametrize("raw_unit", ["", "   ", 42])
def test_blank_or_non_string_units_are_unknown(raw_unit):
    assert normalize_units([raw_unit]) == [NormalizedUnit("Unknown", None)]


def test_units_not_in_dictionary_go_to_classifier(monkeypatch):
    calls = []

    def fake_predict(raw_units):
        calls.append(raw_units)
        return [f"predicted {u}" for u in raw_units]

    monkeypatch.setattr(
        "climatextract.helpers._predict_unit_normalizations", fake_predict)

    result = normalize_units(["xyz", "kt CO2e", "abc", "xyz"])

    assert calls == [["xyz", "abc"]]  # one batch, each distinct unit once
    assert result == [
        NormalizedUnit("predicted xyz", "classifier"),
        NormalizedUnit("kt CO2e", "dictionary"),
        NormalizedUnit("predicted abc", "classifier"),
        NormalizedUnit("predicted xyz", "classifier"),
    ]


def test_bundled_classifier_returns_a_unit():
    [result] = normalize_units(["tonnes of CO2-equivalent emitted (xyz)"])
    assert result.method == "classifier"
    assert isinstance(result.unit, str)


@pytest.mark.parametrize("raw_value, scope, expected", [
    (5000, "1", NormalizedUnit("t CO2e", "dictionary (corrected from Mt CO2e to t CO2e)")),
    (50, "1", NormalizedUnit("Mt CO2e", "dictionary")),      # below threshold
    (500, "3", NormalizedUnit("Mt CO2e", "dictionary")),     # scope 3 threshold is 1000
    (5000, "3", NormalizedUnit("t CO2e", "dictionary (corrected from Mt CO2e to t CO2e)")),
    (5000, None, NormalizedUnit("Mt CO2e", "dictionary")),   # unknown scope
])
def test_ambiguous_mt_is_corrected_for_large_values(raw_value, scope, expected):
    normalized = [NormalizedUnit("Mt CO2e", "dictionary")]
    assert correct_ambiguous_mt(["m t CO2e"], normalized, [raw_value], [scope]) == [expected]


def test_unambiguous_mt_is_not_corrected():
    normalized = [NormalizedUnit("Mt CO2e", "dictionary")]
    assert correct_ambiguous_mt(
        ["million t CO2e"], normalized, [5000], ["1"]) == normalized


def test_only_mt_units_are_corrected():
    normalized = [NormalizedUnit("t CO2e", "dictionary")]
    assert correct_ambiguous_mt(["m t CO2e"], normalized, [5000], ["1"]) == normalized


def test_values_are_multiplied_by_unit_factor():
    assert standardize_values(
        [2, "1.5", 7], ["kt CO2e", "Mt CO2e", "t CO2e"]) == [2000.0, 1_500_000.0, 7.0]


@pytest.mark.parametrize("raw_value, normalized_unit", [
    (None, "kt CO2e"),
    ("n/a", "kt CO2e"),
    (2, None),
    (2, "Unknown"),
])
def test_missing_value_or_factor_gives_none(raw_value, normalized_unit):
    assert standardize_values([raw_value], [normalized_unit]) == [None]


def test_correct_ambiguous_mt_rejects_inputs_of_different_length():
    normalized = [NormalizedUnit("Mt CO2e", "dictionary")] * 2
    with pytest.raises(ValueError):
        correct_ambiguous_mt(["m t CO2e"] * 2, normalized, [5000], ["1", "1"])


def test_standardize_values_rejects_inputs_of_different_length():
    with pytest.raises(ValueError, match="same length"):
        standardize_values([1, 2], ["kt CO2e"])
