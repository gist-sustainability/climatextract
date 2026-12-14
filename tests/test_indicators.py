"""Tests for extracting indicators other than CO2 emissions. No LLM or network calls."""

import asyncio
import json

import pandas as pd
import pytest

from climatextract import create_indicator_spec, extract
from climatextract.indicators import standard
from climatextract.indicators.prompt import IndicatorPrompt
from climatextract.indicators.spec import (
    IndicatorSpec,
    generate_indicator_spec,
    load_indicator_spec,
    save_indicator_spec,
)
from climatextract.pipeline import (
    LONG_FORMAT_COLUMNS,
    prepare_indicator_long_format_output_table_from,
)

SPEC = IndicatorSpec(
    name="water withdrawal",
    definition="The sum of all water drawn into the boundaries of the undertaking.",
    typical_units=["m3", "megalitres"],
    search_query="What total water withdrawal did the company report?",
)


class PromptParams:
    """The two LLMParams fields the prompt reads."""
    year_min = 2018
    year_max = 2022


class FakeLlm:
    """Returns a fixed reply instead of calling an LLM."""

    def __init__(self, content):
        self.content = content

    def run_llm(self, prompt):
        self.prompt = prompt
        return {"content": self.content, "logprobs": None}, None


class FakeEmbedModel:
    """Embeds only the indicator name and texts saying "withdrawn" as similar to each other."""

    def get_embeddings(self, texts):
        return [[1.0, 0.0] if text == "water withdrawal" or "withdrawn" in text else [0.0, 1.0]
                for text in texts]


def test_spec_is_generated_from_llm_reply_and_can_be_saved_and_loaded(tmp_path):
    """The LLM writes definition, units and query; name and description are the user's."""
    reply = json.dumps({"definition": "All water drawn in.", "typical_units": ["m3"],
                        "search_query": "What water withdrawal was reported?"})

    spec = generate_indicator_spec(" water withdrawal ", "group total", FakeLlm(f"```json\n{reply}\n```"))

    assert (spec.name, spec.description) == ("water withdrawal", "group total")
    assert spec.definition == "All water drawn in."
    save_indicator_spec(spec, tmp_path / "specs" / "spec.json")
    assert load_indicator_spec(tmp_path / "specs" / "spec.json") == spec


def test_prompt_contains_definition_and_page_text():
    """The prompt sent for a page carries the spec's definition, units and the page."""
    prompt = asyncio.run(IndicatorPrompt(SPEC, PromptParams()).prepare_prompt("PAGE TEXT"))

    assert SPEC.definition in prompt
    assert "m3, megalitres" in prompt
    assert "from 2018 to 2022" in prompt
    assert "PAGE TEXT" in prompt


@pytest.mark.parametrize("reply, expected_values", [
    ('{"entries": [{"year": 2021, "value": 1200.5, "unit": "m3"},'
     ' {"year": 2020, "value": -3, "unit": "m3"}]}', [1200.5]),   # negative entry dropped
    ('{"entries": []}', []),
    ("I could not find anything.", []),                            # not JSON
])
def test_llm_reply_is_parsed_into_values(reply, expected_values):
    """Valid entries become rows; invalid entries and unparseable replies yield none."""
    table = IndicatorPrompt(SPEC, PromptParams()).process_llm_output(
        {"content": reply, "logprobs": None})

    assert table["extracted_value_from_llm"].tolist() == expected_values
    assert {"year", "unit", "value_probability", "raw_llm_response"} <= set(table.columns)


def test_long_format_has_one_row_per_extracted_value():
    """The long format has the CO2 columns, with values and units as extracted."""
    merged = pd.DataFrame({
        "report_name_short": ["a.pdf", "a.pdf"],
        "extracted_year_from_llm": [2021, 2020],
        "extracted_value_from_llm": [1200.5, None],
        "value_probability": [0.9, None],
        "extracted_unit_from_llm": ["m3", None],
        "unit_probability": [0.8, None],
        "extraction_context": ["withdrawal 1,200.5 m3", ""],
        "page_number_used_by_llm": ["12", "13"],
    })

    long_format = prepare_indicator_long_format_output_table_from(merged, "water withdrawal")

    assert list(long_format.columns) == LONG_FORMAT_COLUMNS
    assert long_format.dropna(axis="columns").to_dict("records") == [{
        "report_id": "a.pdf", "year": 2021, "indicator": "water withdrawal",
        "value_raw": 1200.5, "value_score": 0.9, "unit_raw": "m3", "unit_score": 0.8,
        "extraction_context": "withdrawal 1,200.5 m3", "page": "12"}]


def test_standard_pages_are_selected_by_meaning_and_by_keyword(monkeypatch):
    """A glossary page shares the indicator's words but not its meaning; both kinds are kept."""
    monkeypatch.setattr(standard, "PAGES_BY_MEANING", 1)
    monkeypatch.setattr(standard, "PAGES_BY_KEYWORD", 1)
    pages = ["Contents", "Total water withdrawn shall be disclosed.",
             "Glossary. Water discharge: effluents. Water withdrawal: water drawn in.", "Annex"]

    text = standard.Standard(pages).text_for("water withdrawal", FakeEmbedModel())

    assert text == f"[Page 2]\n{pages[1]}\n\n[Page 3]\n{pages[2]}"


def test_standard_text_goes_into_the_spec_prompt():
    """With a standard, the LLM is given its pages; the spec records which standard."""
    llm = FakeLlm('{"definition": "d", "search_query": "q"}')

    spec = generate_indicator_spec("water withdrawal", None, llm, "[Page 2]\nPAGE TEXT",
                                   standard="esrs.pdf")

    assert "STANDARD TEXT" in llm.prompt and "PAGE TEXT" in llm.prompt
    assert spec.standard == "esrs.pdf"
    generate_indicator_spec("water withdrawal", None, llm)
    assert "STANDARD TEXT" not in llm.prompt and "<<" not in llm.prompt


def test_extract_rejects_spec_together_with_indicator_name():
    """A spec already names its indicator, so passing both is ambiguous."""
    with pytest.raises(ValueError, match="either indicator_spec or indicator"):
        extract("reports/", indicator="water withdrawal", indicator_spec="spec.json")


def test_existing_spec_file_is_not_overwritten(tmp_path, monkeypatch):
    """A spec file may have been edited, so generating it again must be asked for."""
    monkeypatch.chdir(tmp_path)
    save_indicator_spec(SPEC, "indicator_specs/water_withdrawal.json")

    with pytest.raises(FileExistsError, match="overwrite=True"):
        create_indicator_spec("Water withdrawal")
