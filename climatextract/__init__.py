"""
ClimXtract - Extract CO2 emissions data from PDF sustainability reports.

Public API:
    extract(pdf_input, enable_mlflow, config_path, verbose) - Extract emissions data
    extract_and_evaluate(pdf_input, gold_standard_path, enable_mlflow, config_path, verbose) - Extract and evaluate

Configuration:
    Create a `climatextract.toml` file in your project root to configure the extraction.
    See the package documentation for available options.

Example:
    from climatextract import extract, extract_and_evaluate

    # Simple extraction (no MLflow)
    results_path = extract("./reports/")

    # Extraction with full MLflow tracking (params, metrics, artifacts, traces, OpenAI calls)
    results_path = extract("./reports/", enable_mlflow=True)

    # Extraction with evaluation
    results_path = extract_and_evaluate(
        "./reports/",
        gold_standard_path="./gold_standard.csv"
    )

    # Extraction with evaluation and MLflow tracking
    results_path = extract_and_evaluate(
        "./reports/",
        gold_standard_path="./gold_standard.csv",
        enable_mlflow=True
    )

    # Verbose mode with detailed per-PDF output
    results_path = extract("./reports/", verbose=True)
"""

import importlib
import warnings
import os
from typing import TYPE_CHECKING

# Disable MLflow artifact upload progress bar
os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

# Suppress transformers/tokenizers output before they are imported
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Suppress all warnings from these modules
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", module="urllib3")
warnings.filterwarnings("ignore", message=".*Creating a trace within the default experiment.*")
warnings.filterwarnings("ignore", message=".*mlflow.tracing.*")
# llama-index's ``Field(validate_default=True)`` usage is flagged by
# pydantic 2.12+. Harmless, will self-resolve when llama-index updates.
warnings.filterwarnings("ignore", message=".*validate_default.*")


# Import nothing heavy here: PDF parse workers (subinterpreters, Python 3.14+) run this
# file too, and cannot load numpy, pandas or duckdb. The public API is imported on
# first use with lazy imports.
if TYPE_CHECKING:
    from climatextract.main import extract, extract_and_evaluate


def __getattr__(name: str):
    """Lazy imports.

    Called by Python only for names not defined in this file (PEP 562).

    `from climatextract import extract` lands here and imports climatextract.main
    (with pandas, duckdb, ...) on first use. Parse workers never ask, so never load it."""
    if name in __all__:
        return getattr(importlib.import_module("climatextract.main"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.3.5"
__all__ = ["extract", "extract_and_evaluate"]

