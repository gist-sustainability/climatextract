# API Reference

This page documents the public API for climatextract. These are the only functions needed for typical usage.

---

## `extract`

Extract CO₂ emissions data from PDF reports, or another indicator if one is given.

```python
from climatextract import extract

result_path = extract(
    pdf_input="./data/pdfs/company_report.pdf",
    config_path="climatextract.toml",
    enable_mlflow=False
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pdf_input` | `str \| List[str] \| None` | `None` | A directory path (processes all PDFs), a single file path, or a list of file paths. If `None`, uses `filename_list` from config. |
| `config_path` | `str` | `"climatextract.toml"` | Path to configuration file. |
| `enable_mlflow` | `bool` | `False` | Whether to log results to MLflow. If `True`, uses MLflow settings from config. |
| `verbose` | `bool` | `False` | Show detailed per-PDF output. |
| `llm` | `LlmHandler \| None` | `None` | Custom LLM handler (keyword-only). If `None`, uses the default Azure AI Foundry adapter. See [Custom Providers](../user-guide/custom-providers.md). |
| `embedder` | `EmbeddingModelHandler \| None` | `None` | Custom embedding handler (keyword-only). If `None`, uses the default Azure AI Foundry adapter. See [Custom Providers](../user-guide/custom-providers.md). |
| `indicator` | `str \| None` | `None` | Name of an indicator to extract instead of CO₂ emissions, e.g. `"water withdrawal"` (keyword-only). See [Other Indicators](../user-guide/other-indicators.md). |
| `indicator_description` | `str \| None` | `None` | Optional clarification of what `indicator` means (keyword-only). |
| `indicator_spec` | `str \| None` | `None` | Path to a spec file written by `create_indicator_spec()` (keyword-only). Use instead of `indicator`. |

### Returns

| Type | Description |
|------|-------------|
| `str \| None` | Path to the results directory, or `None` if extraction failed. |

### Examples

**Single PDF:**

```python
result = extract("./data/pdfs/report.pdf")
```

**Directory of PDFs:**

```python
result = extract("./data/pdfs/sample_reports/")
```

**Multiple specific files:**

```python
result = extract([
    "./data/pdfs/report1.pdf",
    "./data/pdfs/report2.pdf"
])
```

**With MLflow tracking:**

```python
result = extract(
    pdf_input="./data/pdfs/",
    enable_mlflow=True
)
```

**With a custom provider handler:**

```python
from climatextract import extract
from climatextract.adapters.azure_ai_foundry import (
    AzureAIFoundryEmbeddingHandler,
    AzureAIFoundryLlmHandler,
)

llm = AzureAIFoundryLlmHandler()
embedder = AzureAIFoundryEmbeddingHandler()

result_path = extract("./data/pdfs/", llm=llm, embedder=embedder) 
```

**Another indicator:**

```python
result = extract("./data/pdfs/", indicator="water withdrawal")
```

---

## `extract_and_evaluate`

Extract CO₂ emissions data and evaluate against a gold standard dataset.

```python
from climatextract import extract_and_evaluate

result_path = extract_and_evaluate(
    pdf_input="./data/pdfs/sample_reports/",
    gold_standard_path="./data/evaluation_dataset/gold_standard.csv",
    config_path="climatextract.toml",
    enable_mlflow=False
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pdf_input` | `str \| List[str] \| None` | `None` | A directory path, single file path, or list of file paths. If `None`, uses config. |
| `gold_standard_path` | `str \| None` | `None` | Path to gold standard CSV. If `None`, uses `gold_standard` from config. |
| `config_path` | `str` | `"climatextract.toml"` | Path to configuration file. |
| `enable_mlflow` | `bool` | `False` | Whether to log results and metrics to MLflow. |
| `verbose` | `bool` | `False` | Show detailed per-PDF output. |
| `llm` | `LlmHandler \| None` | `None` | Custom LLM handler (keyword-only). If `None`, uses the default Azure AI Foundry adapter. See [Custom Providers](../user-guide/custom-providers.md). |
| `embedder` | `EmbeddingModelHandler \| None` | `None` | Custom embedding handler (keyword-only). If `None`, uses the default Azure AI Foundry adapter. See [Custom Providers](../user-guide/custom-providers.md). |

### Returns

| Type | Description |
|------|-------------|
| `str \| None` | Path to the results directory (includes evaluation files), or `None` if failed. |

### Examples

**Basic evaluation:**

```python
result = extract_and_evaluate(
    pdf_input="./data/pdfs/test_set/",
    gold_standard_path="./data/evaluation_dataset/gold_standard.csv"
)
```

**Using config defaults:**

```python
# Uses pdf_input and gold_standard from climatextract.toml
result = extract_and_evaluate()
```

**With MLflow tracking:**

```python
result = extract_and_evaluate(
    pdf_input="./data/pdfs/",
    gold_standard_path="./data/evaluation/gold.csv",
    enable_mlflow=True
)
```

---

## `create_indicator_spec`

Generate the spec for an indicator other than CO₂ emissions and save it, to review or edit before extraction.

```python
from climatextract import create_indicator_spec

spec_path = create_indicator_spec("water withdrawal")
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `indicator` | `str` | required | Name of the indicator, e.g. `"water withdrawal"`. |
| `description` | `str \| None` | `None` | Optional clarification of what `indicator` means. |
| `config_path` | `str` | `"climatextract.toml"` | Path to configuration file. |
| `llm` | `LlmHandler \| None` | `None` | Custom LLM handler (keyword-only). If `None`, uses the default Azure AI Foundry adapter. See [Custom Providers](../user-guide/custom-providers.md). |
| `embedder` | `EmbeddingModelHandler \| None` | `None` | Custom embedding handler (keyword-only). If `None`, uses the default Azure AI Foundry adapter. See [Custom Providers](../user-guide/custom-providers.md). |
| `standard` | `str \| None` | ESRS (2026) | URL of the PDF of a reporting standard to base the definition on (keyword-only). If `None`, the LLM defines the indicator from memory. |
| `overwrite` | `bool` | `False` | Replace an existing spec file for this indicator (keyword-only). |

### Returns

| Type | Description |
|------|-------------|
| `str` | Path to the spec file, `indicator_specs/<indicator>.json`. |

### Examples

**Review the spec, then extract:**

```python
spec_path = create_indicator_spec("water withdrawal")
result = extract("./data/pdfs/", indicator_spec=spec_path)
```

---

## Import

All three functions are available directly from the `climatextract` package:

```python
from climatextract import extract, extract_and_evaluate, create_indicator_spec
```

---

## Next Steps

- [Configuration](../user-guide/configuration.md) – Customize extraction behavior
- [Other Indicators](../user-guide/other-indicators.md) – Extract indicators other than CO₂ emissions
- [Background](../research/background.md) – Academic context and motivation
