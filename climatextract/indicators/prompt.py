"""Extraction prompt and output parser for one indicator, built from an ``IndicatorSpec``."""

import logging
from typing import List, Optional

import pandas as pd
from llama_index.core import PromptTemplate
from llama_index.core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, ValidationError, confloat

import climatextract.helpers as helpers
from climatextract.indicators._json import extract_json_object
from climatextract.indicators.spec import IndicatorSpec
from climatextract.prompts_with_prompt_parsers import PromptProcessorInterface

logger = logging.getLogger(__name__)

RULES = (
    "Extract only values of the indicator as defined above. The definition decides, not "
    "the report's wording: skip a value that the report labels with the indicator's name "
    "if the excerpt shows that it measures something else, and extract a value under a "
    "different label if the excerpt shows that it meets the definition. If the excerpt "
    "does not say what a value labelled with the indicator's name measures, extract it.\n"
    "The numbers must describe the complete company or group. Skip a value if the excerpt "
    "shows that it covers only part of the company, such as selected sites, countries, "
    "subsidiaries or business units. A value still counts as complete if the excerpt "
    "describes what is left out as minor, for example about 1% of the company. If the "
    "excerpt does not state a limitation, do not assume one.\n"
    "Do not extract breakdowns by source, site, geography, business unit, product or "
    "component, and never add breakdowns together to create a total.\n"
    "Only extract absolute values (a quantity with a unit). Do not extract intensities "
    "(anything 'per' something), percentages, ratios, year-over-year changes, targets, "
    "forecasts or savings.\n"
    "Do not calculate or convert. Report each value and unit exactly as printed.\n"
    "Return one entry for every qualifying value. If there are none, return an empty "
    "entries list.\n"
)


class IndicatorEntry(BaseModel):
    """One extracted value."""

    year: Optional[int] = Field(None, description="Reporting year of the value, e.g. 2021.")
    value: Optional[confloat(ge=0)] = Field(
        None, description="The absolute numeric value, e.g. 12093.0.")
    unit: Optional[str] = Field(
        None, description="Unit as written in the report, e.g. 'megalitres', 'GJ'.")


class IndicatorEntries(BaseModel):
    """The JSON object the LLM returns for one page."""

    entries: List[IndicatorEntry] = Field(
        default_factory=list, description="List of extracted values.")


class IndicatorPrompt(PromptProcessorInterface):
    """Asks the LLM for the values of one indicator on a page and parses its JSON reply."""

    def __init__(self, spec: IndicatorSpec, prompt_params):
        min_year = prompt_params.year_min if prompt_params.year_min is not None else 2010
        max_year = prompt_params.year_max if prompt_params.year_max is not None else 2024

        units = ""
        if spec.typical_units:
            units = ("Typical units (examples, not a whitelist): "
                     + ", ".join(spec.typical_units) + ".\n")

        self.query = (
            "You are a sustainability-reporting analyst. Extract the company-wide absolute "
            f"values of the indicator \"{_escape(spec.name)}\" from an excerpt of a "
            "corporate report.\n\n"
            f"INDICATOR DEFINITION:\n{_escape(spec.definition)}\n\n"
            f"SPECIFICATIONS:\n{RULES}{_escape(units)}\n"
            f"Year range for the search: only extract values from {min_year} to {max_year}.\n\n"
            "Here is the excerpt: \n {context_str}"
        )
        self.parser = PydanticOutputParser(output_cls=IndicatorEntries)

    async def prepare_prompt(self, doc_text: str) -> str:
        prompt_tmpl = PromptTemplate(template=self.query, output_parser=self.parser)
        return prompt_tmpl.format(context_str=doc_text)

    def process_llm_output(self, llm_output) -> pd.DataFrame:
        """Parse the JSON reply; a reply that cannot be parsed yields no values."""
        raw_output = str(llm_output.get("content", ""))
        logprobs = llm_output.get("logprobs")
        log_blocks = logprobs.content if logprobs else None

        try:
            entries = self._validate_entries(extract_json_object(raw_output))
        except Exception as e:
            logger.warning("Error while processing LLM output: %s", e)
            entries = []
        return self._reformat_output_table(entries, raw_output, log_blocks)

    def _validate_entries(self, content: dict) -> List[dict]:
        """Keep the entries that fit ``IndicatorEntry``, with the values as the LLM wrote them."""
        valid_entries = []
        for entry in content.get("entries", []):
            try:
                valid_entry = IndicatorEntry(**entry).model_dump()
            except (ValidationError, TypeError) as e:
                logger.warning("Validation error for entry %s: %s", entry, e)
                continue
            valid_entry["value_original"] = entry.get("value")
            valid_entry["unit_original"] = entry.get("unit")
            valid_entries.append(valid_entry)
        return valid_entries

    def _reformat_output_table(self, output_list: List, llm_output: str,
                               log_blocks=None) -> pd.DataFrame:
        """Turn the entries into the columns the pipeline expects."""
        if output_list:
            output_table = pd.DataFrame(output_list)
        else:
            output_table = self._fill_no_extractions_table()

        output_table["extracted_year_from_llm"] = pd.to_numeric(
            output_table["year"], errors="coerce")
        output_table["extracted_value_from_llm"] = pd.to_numeric(
            output_table["value"], errors="coerce")

        # Confidence is looked up with the value as the LLM wrote it, before type coercion.
        if log_blocks is not None and output_list:
            output_table["value_probability"] = [
                helpers.compute_value_confidence(value, log_blocks)
                for value in output_table["value_original"]]
            output_table["unit_probability"] = [
                helpers.compute_value_confidence(unit, log_blocks)
                for unit in output_table["unit_original"]]
        else:
            output_table["value_probability"] = pd.NA
            output_table["unit_probability"] = pd.NA

        output_table = output_table.drop(columns=["value_original", "unit_original"])
        output_table["raw_llm_response"] = llm_output
        return output_table

    def _fill_no_extractions_table(self) -> pd.DataFrame:
        """One empty row, so that a page without values still appears in the raw results."""
        return pd.DataFrame(
            [[None] * 5], columns=["year", "value", "unit", "value_original", "unit_original"])


def _escape(text: str) -> str:
    """Escape braces so text from the spec is not read as a template variable."""
    return text.replace("{", "{{").replace("}", "}}")
