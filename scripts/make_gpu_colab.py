"""Build one Colab notebook that runs every GPU experiment on a single load.

The repository's GPU notebooks each load CellGemma themselves. That is right
for reading them one at a time and wrong for actually running them: on a T4 the
load is six to eight minutes, and four loads is half an hour of waiting with a
session that may die in the middle.

This emits one notebook that loads the model once and runs notebooks 03, 04,
04b, 06 and 07 in order against it, printing each result in a form that can be
pasted back. The package travels inside as base64, since the repository is not
published yet.

    python3 -m build --wheel --outdir dist
    python3 scripts/make_gpu_colab.py dist/*.whl colab/gpu_run.ipynb

Two settings differ from the repository notebooks, and both come from a run
that failed: ``top_k`` is 200 rather than 1000, and generation keeps only the
last position's logits. A 1000-gene sentence materialises a logits tensor over
the whole vocabulary for every prompt position and exhausts a T4.
"""
from __future__ import annotations

import base64
import json
import pathlib
import sys
import textwrap


def md(t: str) -> dict:
    ls = t.split("\n")
    return {"cell_type": "markdown", "metadata": {},
            "source": [l + "\n" for l in ls[:-1]] + [ls[-1]]}


def code(t: str) -> dict:
    ls = t.split("\n")
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
            "source": [l + "\n" for l in ls[:-1]] + [ls[-1]]}


INTRO = """# CellGemma: tots els experiments de GPU en una sola càrrega

Aquest quadern corre el que als quaderns 03, 04, 04b, 06 i 07 del repositori
està repartit, **carregant el model una sola vegada**.

A una T4 la càrrega són 6–8 minuts. Fer-la quatre vegades és mitja hora
d'espera i una sessió que es pot morir pel mig.

**Abans de començar:** Entorn d'execució → Canvia el tipus d'entorn → **GPU (T4)**.

Després executa les cel·les en ordre. Cada secció imprimeix el seu resultat en
un bloc que pots copiar i enganxar tal qual.

Dues coses són diferents dels quaderns del repositori, i totes dues venen d'una
execució que va petar:

- `top_k = 200` en lloc de 1000. Una frase de 1000 gens materialitza un tensor
  de logits sobre tot el vocabulari per a cada posició del prompt i es menja la
  T4 sencera.
- La generació es queda només amb els logits de l'última posició.

---"""

BOOT = '''# --- arrencada ---
import base64, importlib, pathlib, site, subprocess, sys

PAQUET = """\\
{blob}"""

ruta = pathlib.Path("/tmp/{wheel}")
ruta.write_bytes(base64.b64decode(PAQUET))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(ruta)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers", "accelerate", "safetensors",
                "huggingface_hub", "bitsandbytes"], check=True)
importlib.invalidate_caches()
for d in list(site.getsitepackages()) + [site.getusersitepackages()]:
    if d not in sys.path:
        sys.path.insert(0, d)

import torch
if not torch.cuda.is_available():
    raise SystemExit("No hi ha GPU. Entorn d'execucio > Canvia el tipus d'entorn > GPU (T4)")
gb = torch.cuda.get_device_properties(0).total_memory / 2**30
USE_4BIT = gb < 20
print(f"{{torch.cuda.get_device_name(0)}}, {{gb:.1f}} GiB, 4-bit={{USE_4BIT}}")
print("bfloat16 disponible:", torch.cuda.is_bf16_supported())
'''

LOAD = '''# --- carrega del model: nomes una vegada ---
import numpy as np
from cellsentence.cellgemma import (CellGemmaRunner, MODEL_ID, ABLATION_ARMS,
                                    STRUCTURE_VS_PHARMACOLOGY)
from cellsentence.prompts import build_prompt, drug_perturbation_text
from cellsentence.sentences import (to_cell_sentence, mean_shift_profile,
                                    parse_residual_tokens, reconstruct_from_ranks)

runner = CellGemmaRunner(MODEL_ID, load_in_4bit=USE_4BIT)
print("carregat:", MODEL_ID, "| quantitzat:", runner.quantized)

# Dades de suport, les mateixes a totes les seccions perque les comparacions
# siguin entre elles i no entre conjunts diferents.
TOP_K = 200
rng = np.random.default_rng(0)
gene_names = np.array([f"GENE{i:04d}" for i in range(2000)], dtype=object)
control = rng.gamma(2.0, 1.5, size=2000)
mean_glob = mean_shift_profile(control, rng.normal(0.0, 0.3, size=2000))
source_s = to_cell_sentence(control, gene_names, top_k=TOP_K)
mean_s = to_cell_sentence(mean_glob, gene_names, top_k=TOP_K)

def gene_set(text, n=50):
    up, down = parse_residual_tokens(text)
    return set(up[:n]) | set(down[:n])

def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else float("nan")

PANOBINOSTAT = ("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1")
print("preparat")
'''

S03 = '''# ═══ 03 · el prompt arriba i el model respon ═══
prompt = build_prompt(
    drug_perturbation_text(PANOBINOSTAT[0], PANOBINOSTAT[1], 0.5), source_s, mean_s)
print(f"caracters del prompt: {len(prompt):,}\\n")
raw = runner.generate(prompt, max_new_tokens=128, seed=0, temperature=0.0)
print(raw[:500])

up, down = parse_residual_tokens(raw)
print(f"\\n{len(up)} amunt, {len(down)} avall")
print("amunt:", up[:8])
print("avall:", down[:8])
print("\\n===== COPIA DES D'AQUI =====")
print(f"03 | prompt {len(prompt)} car | {len(up)} up, {len(down)} down")
print("===== FINS AQUI =====")
'''

S04 = '''# ═══ 04 · d'on ve el senyal: del nom o de l'estructura? ═══
# Cinc braços. El clau es el "null": el prompt de veritat amb la concentracio
# escrita 0.50 en lloc de 0.5. No canvia res quimic, o sigui que el que
# puntua es la deriva del model. Es el zero de l'escala.
prompts = runner.ablation_prompts(
    drug_name=PANOBINOSTAT[0], smiles=PANOBINOSTAT[1], concentration_um=0.5,
    control_expression=control, mean_global_expression=mean_glob,
    gene_names=gene_names, top_k=TOP_K)

outs = {k: runner.generate(p, max_new_tokens=128, temperature=0.0)
        for k, p in prompts.items()}
sets = {k: gene_set(v) for k, v in outs.items()}
base = sets["true"]

J04 = {k: jaccard(base, s) for k, s in sets.items()}
floor04 = J04.get("null", float("nan"))
print(f"{'brac':14s} {'Jaccard':>8s}")
for k, v in J04.items():
    marca = "  <- TERRA DE SOROLL" if k == "null" else ""
    print(f"{k:14s} {v:8.3f}{marca}")

print(f"\\nterra de soroll: {floor04:.3f}")
sota = [k for k, v in J04.items() if k not in ("true", "null") and v < floor04]
print(f"braços per sota del terra: {sota if sota else 'cap'}")
print("===== COPIA DES D'AQUI =====")
print("04 | " + " | ".join(f"{k}={v:.3f}" for k, v in J04.items()))
print("===== FINS AQUI =====")
'''

S04B = '''# ═══ 04b · la mateixa molecula, escrita d'una altra manera ═══
# El brac decisiu: panobinostat reescrit. Mateix InChIKey, mateixa
# estereoquimica, Tanimoto 1,000, i el 9% del text en comu.
sp = runner.series_prompts(
    concentration_um=0.5, control_expression=control,
    mean_global_expression=mean_glob, gene_names=gene_names,
    top_k=TOP_K, mask_names=True)
souts = {k: runner.generate(p, max_new_tokens=128, temperature=0.0)
         for k, p in sp.items()}
ssets = {k: gene_set(v) for k, v in souts.items()}
ref = ssets["reference"]

print(f"{'brac':32s} {'Tanimoto':>9s} {'text':>6s} {'Jaccard':>8s}")
J = {}
for c in STRUCTURE_VS_PHARMACOLOGY:
    J[c.key] = jaccard(ref, ssets[c.key])
    print(f"{c.key:32s} {c.tanimoto_to_reference:9.3f} "
          f"{c.text_overlap_to_reference:6.3f} {J[c.key]:8.3f}")

print(f"\\nterra de soroll (del 04): {floor04:.3f}")
rew = J["same_molecule_rewritten"]
print(f"la mateixa molecula reescrita: {rew:.3f}")
print(f"per sota del terra? {rew < floor04}")
print("===== COPIA DES D'AQUI =====")
print(f"04b | terra={floor04:.3f} | " + " | ".join(f"{k}={v:.3f}" for k, v in J.items()))
print("===== FINS AQUI =====")
'''

S06 = '''# ═══ 06 · fa servir la dosi? ═══
CONCS = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
files = []
for c in CONCS:
    p = build_prompt(drug_perturbation_text(PANOBINOSTAT[0], PANOBINOSTAT[1], c),
                     source_s, mean_s)
    r = runner.generate(p, max_new_tokens=256, temperature=0.0)
    u, d = parse_residual_tokens(r)
    files.append({"conc": c, "up": len(u), "down": len(d),
                  "total": len(u) + len(d), "primers": tuple(u[:3])})

print(f"{'conc (uM)':>10s} {'amunt':>6s} {'avall':>6s} {'total':>6s}  primers")
for f in files:
    print(f"{f['conc']:10.2f} {f['up']:6d} {f['down']:6d} {f['total']:6d}  {f['primers']}")

from scipy.stats import spearmanr
rho, pv = spearmanr([f["conc"] for f in files], [f["total"] for f in files])
iguals = len({f["primers"] for f in files}) == 1
print(f"\\nSpearman rho = {rho:.3f} (p = {pv:.3f})")
print(f"conjunts identics a tot el rang? {iguals}")
# |rho| sol ignora el signe i la significacio. Un rho negatiu vol dir mes
# farmac i MENYS gens canviats, que no es una dosi-resposta que sobreviu
# sino una dosi-resposta invertida.
spread = (max(t for t in [f["total"] for f in files]) -
          min(f["total"] for f in files)) / (sum(f["total"] for f in files)/len(files))
if pv >= 0.05:
    print(f"NO SEPARABLE DEL SOROLL: p = {pv:.3f} amb n = {len(files)}. Els recomptes")
    print(f"cobreixen el {spread:.1%} de la seva mitjana a tot el rang.")
elif rho < 0:
    print(f"INVERTIDA: rho = {rho:.3f}. Mes farmac, menys gens. Sigui el que sigui")
    print("que fa el model amb el numero, no es dosi-resposta.")
elif abs(rho) < 0.3:
    print("ABANDONAR: cap relacio monotona amb la dosi.")
else:
    print("la dosi sobreviu a aquest compost")
print("===== COPIA DES D'AQUI =====")
print(f"06 | rho={rho:.3f} p={pv:.3f} identics={iguals} | " +
      " ".join(f"{f['conc']}:{f['total']}" for f in files))
print("===== FINS AQUI =====")
'''

S07 = '''# ═══ 07 · la resposta depen de la cel·lula? ═══
# Mateix farmac, dues cel·lules de control diferents. Si la resposta no es
# mou, el model no fa servir el context, i aleshores no esta predint una
# resposta cel·lular sino recitant un efecte de farmac.
rng2 = np.random.default_rng(7)
altra = rng2.gamma(2.0, 1.5, size=2000)
altra_s = to_cell_sentence(altra, gene_names, top_k=TOP_K)
altra_m = to_cell_sentence(mean_shift_profile(altra, rng2.normal(0, 0.3, 2000)),
                           gene_names, top_k=TOP_K)

pa = build_prompt(drug_perturbation_text(*PANOBINOSTAT, 0.5), source_s, mean_s)
pb = build_prompt(drug_perturbation_text(*PANOBINOSTAT, 0.5), altra_s, altra_m)
ra = runner.generate(pa, max_new_tokens=128, temperature=0.0)
rb = runner.generate(pb, max_new_tokens=128, temperature=0.0)
j_ctx = jaccard(gene_set(ra), gene_set(rb))

print(f"mateix farmac, dues cel·lules diferents: Jaccard = {j_ctx:.3f}")
print(f"terra de soroll (del 04):                          {floor04:.3f}")
print()
if j_ctx >= floor04:
    print("NO FA SERVIR EL CONTEXT: canviar la cel·lula mou la resposta menys")
    print("que no canviar res. Llavors no prediu una resposta cel·lular.")
else:
    print("FA SERVIR EL CONTEXT: canviar la cel·lula mou la resposta mes que")
    print("el terra. Quant, i si va en la direccio bona, es una altra pregunta.")
print("===== COPIA DES D'AQUI =====")
print(f"07 | context={j_ctx:.3f} terra={floor04:.3f}")
print("===== FINS AQUI =====")
'''

FINAL = """## Ja està

Enganxa'm els blocs entre `COPIA DES D'AQUI` i `FINS AQUI` de cada secció i els
poso als quaderns del repositori, amb la data i la GPU.

Si alguna secció peta per memòria, baixa `TOP_K` a 100 a la cel·la de càrrega i
torna a executar **només** aquella secció: el model ja està carregat i no cal
tornar a esperar.

Això val mentre no toquis l'entorn. **Si canvies el tipus d'entorn, executa-ho
tot des de dalt**: el canvi reinicia la màquina, s'emporta el paquet instal·lat
i buida el model de la memòria."""


def main(wheel: pathlib.Path, dest: pathlib.Path) -> None:
    blob = "\n".join(textwrap.wrap(
        base64.b64encode(wheel.read_bytes()).decode(), 100))
    nb = {"cells": [
        md(INTRO),
        code(BOOT.format(blob=blob, wheel=wheel.name)),
        md("## Carrega del model\n\nSis a vuit minuts a una T4. Només una vegada."),
        code(LOAD),
        md("## 03 · el muntatge funciona"), code(S03),
        md("## 04 · d'on ve el senyal, i el terra de soroll\n\n"
           "Aquesta secció fixa el terra que les dues següents fan servir."),
        code(S04),
        md("## 04b · la prova d'invariància"), code(S04B),
        md("## 06 · fa servir la dosi?"), code(S06),
        md("## 07 · fa servir la cèl·lula?"), code(S07),
        md(FINAL)],
        "metadata": {"colab": {"provenance": [], "toc_visible": True},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "accelerator": "GPU"},
        "nbformat": 4, "nbformat_minor": 5}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print(f"written to {dest}", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
