"""Sample run: extract another indicator than CO2 emissions."""

from climatextract import create_indicator_spec, extract
from climatextract.adapters.azure_ai_foundry import (
    AzureAIFoundryEmbeddingHandler,
    AzureAIFoundryLlmHandler,
)


llm = AzureAIFoundryLlmHandler()
embedder = AzureAIFoundryEmbeddingHandler()

# Writes indicator_specs/water_withdrawal.json. To review or edit the spec before a run,
# remove overwrite=True, which replaces the file each time this script runs.
# extract(indicator="water withdrawal") does both steps in one call.
spec_path = create_indicator_spec(
    "water withdrawal", llm=llm, embedder=embedder, overwrite=True)

result = extract(indicator_spec=spec_path, llm=llm, embedder=embedder)

print(f"Done — results at {result}")
