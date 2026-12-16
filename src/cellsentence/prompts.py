"""Assembling CellGemma prompts.

The published template is rigid: the documentation states that rewording it,
adding a system prompt or adding a thinking token degrades predictions. So
this module keeps the structure fixed and only fills in the slots.
"""
from __future__ import annotations

__all__ = ["INSTRUCTION", "drug_perturbation_text", "knockdown_perturbation_text", "build_prompt"]

# Paraphrased from the published description. The official preamble ships
# with the model; load it from the model repo for exact reproduction.
INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds to "
    "the perturbation described above, and predict the residual from the "
    "dataset mean given in 'Mean Global prediction:'."
)


def drug_perturbation_text(name: str, smiles: str, concentration_um: float) -> str:
    """Three lines describing a small-molecule perturbation."""
    return (
        f"Drug name: {name}\n"
        f"Drug SMILES: {smiles}\n"
        f"Concentration: {concentration_um} uM"
    )


def knockdown_perturbation_text(kg_sentence: str) -> str:
    """One line describing a genetic knockdown.

    ``kg_sentence`` is the target's knowledge-graph sentence, which ships
    with the model as ``kg_sentences.json``.
    """
    return f"Gene knockdown: {kg_sentence}"


def build_prompt(perturbation_text: str, source_sentence: str, mean_global_sentence: str) -> str:
    """Assemble the full prompt in the documented order.

    Order is: instruction, perturbation metadata, ``Source:``,
    ``Mean Global prediction:``, then a bare ``Target:`` for the model to
    complete.
    """
    return (
        f"{INSTRUCTION}\n"
        f"{perturbation_text}\n"
        f"Source: {source_sentence}\n"
        f"Mean Global prediction: {mean_global_sentence}\n"
        f"Target: "
    )
