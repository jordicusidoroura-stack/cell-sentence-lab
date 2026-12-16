"""Thin wrapper around the open CellGemma weights.

Needs a GPU and a model download, so it is kept out of ``__init__`` and
imported only by the notebooks that use it.

STATUS: this module is written from the published model card and inference
documentation. It has not been executed against the real weights by the
repository author. Treat the first run as a test of this file, not of the
model, and open an issue if a field name has drifted.
"""
from __future__ import annotations

from dataclasses import dataclass

from .prompts import build_prompt, drug_perturbation_text
from .sentences import parse_residual_tokens, to_cell_sentence

__all__ = ["MODEL_ID", "CellGemmaRunner", "AblationArm", "ABLATION_ARMS"]

MODEL_ID = "google/cellgemma-e4b"

# A valid SMILES for an unrelated molecule, used as the decoy arm.
DECOY_SMILES = "CC(=O)Oc1ccccc1C(=O)O"  # aspirin


@dataclass(frozen=True)
class AblationArm:
    """One arm of the 'does it read chemistry?' experiment."""

    key: str
    label: str
    description: str


ABLATION_ARMS = (
    AblationArm("true", "True SMILES", "the real molecule, named correctly"),
    AblationArm(
        "decoy",
        "Decoy SMILES + masked name",
        "a valid SMILES for a different molecule, AND a generic compound name. "
        "Masking the name is essential: leave the real name in and the model can "
        "identify the drug without reading the structure, so a null result would "
        "tell you nothing.",
    ),
    AblationArm("none", "No SMILES, masked name", "the structure line removed entirely"),
)


class CellGemmaRunner:
    """Load the model once, then generate residual gene lists.

    Parameters
    ----------
    load_in_4bit : use bitsandbytes 4-bit quantization. Needed to fit a free
        Colab T4, where bfloat16 weights alone exceed the usable 15 GB. The
        documentation publishes no accuracy benchmark for 4-bit, so absolute
        numbers from a quantized run are not comparable to published ones.
        Relative comparisons across ablation arms remain valid, because every
        arm is degraded identically.
    """

    def __init__(self, model_id: str = MODEL_ID, load_in_4bit: bool = False, device_map: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs = {"device_map": device_map}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            kwargs["dtype"] = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.quantized = load_in_4bit

    def generate(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.7, seed: int | None = None) -> str:
        """Run the model and return only the newly generated text.

        The prompt is wrapped in the documented chat template with
        ``add_special_tokens=False``. Do not add a system prompt.
        """
        import torch

        if seed is not None:
            torch.manual_seed(seed)

        wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inputs = self.tokenizer(wrapped, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        n_in = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
            )
        return self.tokenizer.decode(out[0][n_in:], skip_special_tokens=True)

    def predict_residuals(self, *, drug_name, smiles, concentration_um, control_expression,
                          mean_global_expression, gene_names, top_k=1000, **gen_kwargs):
        """Full single prediction: build the prompt, generate, parse.

        Returns ``(up_genes, down_genes, raw_output)``.
        """
        pert = drug_perturbation_text(drug_name, smiles, concentration_um)
        prompt = build_prompt(
            pert,
            to_cell_sentence(control_expression, gene_names, top_k=top_k),
            to_cell_sentence(mean_global_expression, gene_names, top_k=top_k),
        )
        raw = self.generate(prompt, **gen_kwargs)
        up, down = parse_residual_tokens(raw)
        return up, down, raw

    def ablation_prompts(self, *, drug_name, smiles, concentration_um, control_expression,
                         mean_global_expression, gene_names, top_k=1000) -> dict:
        """Build one prompt per ablation arm, for the chemistry experiment.

        Returns a dict keyed by arm key. The decoy and none arms both mask
        the compound name, for the reason given in ``ABLATION_ARMS``.
        """
        source = to_cell_sentence(control_expression, gene_names, top_k=top_k)
        mean_g = to_cell_sentence(mean_global_expression, gene_names, top_k=top_k)
        masked = "Compound"

        texts = {
            "true": drug_perturbation_text(drug_name, smiles, concentration_um),
            "decoy": drug_perturbation_text(masked, DECOY_SMILES, concentration_um),
            "none": f"Drug name: {masked}\nConcentration: {concentration_um} uM",
        }
        return {k: build_prompt(v, source, mean_g) for k, v in texts.items()}
