"""The ablation design, checked without loading any weights.

``CellGemmaRunner.__init__`` downloads 16 GB, so these tests build an instance
with ``__new__`` and call the prompt-building methods unbound. Nothing here
touches a GPU or the network.
"""

import numpy as np

from cellsentence.cellgemma import ABLATION_ARMS, DECOY_SMILES, CellGemmaRunner




def test_ablation_has_a_noise_floor_arm():
    """Without a null arm the ablation cannot be read.

    On a Colab T4 the three original arms scored Jaccard 0.013-0.039 against
    the true arm, which reads as a large chemistry effect. Greedy decoding
    diverges that much for a cosmetic prompt change too, so the comparison was
    meaningless until a semantically identical arm set the floor.
    """
    keys = {arm.key for arm in ABLATION_ARMS}
    assert "null" in keys, "the ablation needs a noise-floor arm"
    assert "name_only" in keys, "name and structure must be separable"


def test_null_arm_is_semantically_identical_to_true():
    """Same molecule, same name, same concentration: only the spelling differs."""
    runner = CellGemmaRunner.__new__(CellGemmaRunner)  # no weights needed
    rng = np.random.default_rng(0)
    genes = np.array([f"GENE{i:03d}" for i in range(50)], dtype=object)
    expr = rng.gamma(2.0, 1.5, size=50)
    prompts = CellGemmaRunner.ablation_prompts(
        runner,
        drug_name="Panobinostat",
        smiles="CCO",
        concentration_um=0.5,
        control_expression=expr,
        mean_global_expression=expr,
        gene_names=genes,
        top_k=20,
    )
    assert prompts["null"] != prompts["true"], "the null arm must differ textually"
    # ... but only in the concentration's formatting.
    assert prompts["null"].replace("0.50", "0.5") == prompts["true"]
    # The name-only arm keeps the real name and swaps the molecule.
    assert "Panobinostat" in prompts["name_only"]
    assert DECOY_SMILES in prompts["name_only"]
    assert "Panobinostat" not in prompts["decoy"]
