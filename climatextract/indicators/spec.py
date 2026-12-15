"""Specification of one quantitative indicator, and its generation by an LLM."""

from pathlib import Path
import re
from typing import List, Optional

from pydantic import BaseModel, Field

from climatextract.indicators._json import extract_json_object

SPEC_DIR = "indicator_specs"

META_PROMPT = """\
You are a senior corporate-sustainability reporting analyst. You know the European
Sustainability Reporting Standards (ESRS) and the terminology and units used in
real annual and sustainability reports.

TASK
Given an indicator NAME and an optional DESCRIPTION, produce a specification for
retrieving report pages and extracting one quantitative indicator.

The NAME defines the indicator. Treat it as ONE metric reported for the whole
company or consolidated group. Do not expand it into related metrics, components,
sources, sites, or other breakdowns. The DESCRIPTION may clarify or narrow the
NAME; it must never broaden it.

Return one JSON object with EXACTLY these keys:

- definition: The definition of the metric according to <<SOURCE>>, at whole-company
  or group level. State what the metric includes and excludes, so that it can be told
  apart from neighbouring metrics that reports often confuse with it. If <<SOURCE>>
  does not define the metric, use the most widely accepted reporting-standard
  definition and name that standard.
- typical_units: A JSON array of units in which reports commonly state the metric.
  These are examples, not a whitelist.
- search_query: ONE natural-language question for vector search over report pages.
  Use the terminology and units reports are likely to use for this metric. Do not
  include other indicators, exclusions, negations, or Boolean syntax.

Output only the JSON object, with no surrounding prose or Markdown fences.

EXAMPLE
INDICATOR: "water withdrawal"
DESCRIPTION: none provided
{
  "definition": "ESRS E3: the sum of all water drawn into the boundaries of the undertaking from all sources for any use over the course of the reporting period. This is the water taken in, not water consumption (water drawn in and not discharged) and not water discharge.",
  "typical_units": ["m3", "cubic metres", "megalitres", "ML"],
  "search_query": "What total water withdrawal did the company or group report for each year in cubic metres, megalitres, or another volume unit?"
}

<<STANDARD>>INDICATOR: "<<NAME>>"
DESCRIPTION: <<DESCRIPTION>>
"""

STANDARD_BLOCK = """\
STANDARD TEXT
Below are pages of the reporting standard to use, selected by a search for the
indicator name. Base the definition on this text, including its glossary entries,
and cite the requirement as it is numbered there. If these pages do not cover the
metric, say so in the definition.

<<PAGES>>

"""


class IndicatorSpec(BaseModel):
    """What to extract for one indicator, e.g. "water withdrawal".

    ``search_query`` selects the report pages; ``definition`` and
    ``typical_units`` go into the extraction prompt.
    """

    name: str
    definition: str
    typical_units: List[str] = Field(default_factory=list)
    search_query: str
    description: Optional[str] = None
    standard: Optional[str] = None


def spec_path_for(name: str) -> Path:
    """File in which ``create_indicator_spec`` stores the spec of an indicator."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not slug:
        raise ValueError(f"Cannot name a spec file after {name!r}: use letters or digits.")
    return Path(SPEC_DIR) / f"{slug}.json"


def save_indicator_spec(spec: IndicatorSpec, path) -> None:
    """Write a spec to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")


def load_indicator_spec(path) -> IndicatorSpec:
    """Read a spec from a JSON file."""
    return IndicatorSpec.model_validate_json(Path(path).read_text(encoding="utf-8"))


def generate_indicator_spec(name: str, description: Optional[str], llm,
                            standard_text: Optional[str] = None,
                            standard: Optional[str] = None) -> IndicatorSpec:
    """Ask the LLM for the definition, typical units and search query of an indicator.

    Args:
        name: Indicator name, e.g. "water withdrawal".
        description: Optional clarification of what is meant.
        llm: The ``Llm`` wrapper that is also used for extraction.
        standard_text: Pages of a reporting standard to base the definition on.
                       Without it, the LLM defines the indicator from memory.
        standard: URL of the standard, kept in the spec for reference.
    """
    name = name.strip()
    if not name:
        raise ValueError("indicator must be a non-empty name.")
    description = description.strip() if description and description.strip() else None

    standard_block = STANDARD_BLOCK.replace("<<PAGES>>", standard_text) if standard_text else ""
    prompt = (META_PROMPT
              .replace("<<SOURCE>>", "the standard text below" if standard_text else "ESRS")
              .replace("<<NAME>>", name)
              .replace("<<DESCRIPTION>>", description or "none provided")
              .replace("<<STANDARD>>", standard_block))
    response, error = llm.run_llm(prompt)
    if error is not None:
        raise RuntimeError(f"Could not generate the indicator spec: {error}") from error

    generated = extract_json_object(response.get("content", ""))
    return IndicatorSpec(**{**generated, "name": name, "description": description,
                            "standard": standard})
