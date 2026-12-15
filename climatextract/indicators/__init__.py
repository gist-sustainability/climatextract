"""Extraction of quantitative sustainability indicators other than CO2 emissions.

Used when ``extract()`` is called with ``indicator`` or ``indicator_spec``. An
``IndicatorSpec`` (spec.py) provides the search query for page retrieval and
the definition for the extraction prompt (prompt.py).
"""

from climatextract.indicators.spec import IndicatorSpec

__all__ = ["IndicatorSpec"]
