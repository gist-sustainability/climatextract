# Other Indicators

`extract()` extracts CO2 emissions by default. Pass `indicator` to extract another quantitative indicator instead, for example water withdrawal or total energy consumption.

---

## Extract an Indicator

```python
from climatextract import extract

results_path = extract("./reports/", indicator="water withdrawal")
```

An optional `indicator_description` clarifies what you mean:

```python
results_path = extract(
    "./reports/",
    indicator="energy consumption",
    indicator_description="total energy consumption of the group, all energy sources",
)
```

The LLM first writes a spec for the indicator: its definition, typical units and the search query used to find the relevant pages. The definition follows the European Sustainability Reporting Standards (ESRS) where they define the indicator. Values are extracted according to that definition, not according to how a report labels them.

---

## Review the Spec First

The spec is written by an LLM, so two runs can get slightly different specs. To check or change it before a run, and to use the same spec across runs, generate it yourself:

```python
from climatextract import create_indicator_spec, extract

spec_path = create_indicator_spec("water withdrawal")   # indicator_specs/water_withdrawal.json
```

Open the file, edit any field, then pass its path to `extract()`:

```python
results_path = extract("./reports/", indicator_spec="indicator_specs/water_withdrawal.json")
```

`create_indicator_spec()` does not replace an existing spec file, so your edits are safe. To generate the spec again, pass `overwrite=True`.

| Field | Description |
|-------|-------------|
| `name` | The indicator name you passed |
| `description` | The description you passed, if any |
| `definition` | What counts as this indicator; used in the extraction prompt |
| `typical_units` | Example units; used in the extraction prompt |
| `search_query` | Question used to retrieve the relevant pages |
| `standard` | File name of the standard the definition is based on, if any |

---

## Base the Definition on a Standard

Without further input, the LLM defines the indicator from what it remembers of the ESRS. That can be an older version than the one in force. To base the definition on the text of a standard instead, pass its PDF:

```python
spec_path = create_indicator_spec("water consumption", standard="standards/esrs_2026.pdf")
```

The pages of the PDF that cover the indicator are selected (by embedding similarity and by keywords) and given to the LLM, which is told to define the indicator from them and to cite the requirement as numbered there. If the selected pages do not cover the indicator, the definition says so. The PDF is embedded on the first call of a Python session, which takes about 15 seconds for a document of 160 pages; later calls in the same session reuse it.

`standard` is only available in `create_indicator_spec()`; `extract(indicator=...)` always defines the indicator from memory.

---

## Output

```
output/
└── abc123-uuid/
    ├── results_long_format.csv   # One row per extracted value
    ├── raw_results.csv           # Same values with page text and LLM response
    ├── indicator_spec.json       # The spec that was used
    └── config.json               # Parameters, metrics, run info
```

`results_long_format.csv` has the same columns as for CO2 emissions, and `raw_results.csv` the same except for the scope columns (see [Understanding Output](understanding-output.md)). Values and units are saved as printed in the report, in `value_raw` and `unit_raw`.

## Limits

- **No unit standardization or duplicate resolution.** These are only available for CO2 emissions. The columns `value_std`, `unit_std`, `unit_cat`, `dupl_flag` and `select_flag` stay empty, there is no wide format, and a value that appears on two pages is listed twice.
- **Company coverage is judged page by page.** Only values for the complete company or group are wanted, and a value is skipped if its page says that it covers only part of the company, unless the page describes the excluded part as minor. A value is still extracted if that note is on a different page.
- **No evaluation.** `extract_and_evaluate()` does not support other indicators.
