"""Build Colab-ready copies of the notebooks, with the package carried inside.

The notebooks import ``cellsentence``, which Colab does not have. Once this
repository is public the fix is one line -- ``!pip install git+https://...`` --
but before that there is nothing to install from, so each generated notebook
carries the built wheel as base64 in a first cell and installs it on run.

    python3 -m build --wheel --outdir dist
    python3 scripts/make_colab.py dist/cellsentence-0.1.0-py3-none-any.whl colab/

The generated notebooks are NOT committed. They embed a binary blob, they go
stale the moment the package changes, and this repository keeps no data in git.
Regenerate them when you need them.

Colab has numpy but NOT rdkit, which this package needs. The wheel declares it
as a dependency, so pip pulls it from PyPI during the bootstrap: that is the
slow part, about half a minute, and the notebook says so.
"""
from __future__ import annotations

import base64
import json
import pathlib
import sys
import textwrap

INTRO = """## Abans de res: posar `cellsentence` a l'abast

Aquest quadern ve del repositori **cell-sentence-lab**, que encara no és públic. Perquè
funcioni a Colab sense haver de descarregar res, el paquet viatja empaquetat dins la
cel·la de sota.

**Executa la cel·la següent i després la resta del quadern.** Triga uns 30 segons:
Colab no porta RDKit i s'ha de baixar. La resta ja hi és.

> Quan el repositori sigui públic, aquesta cel·la se substitueix per una línia:
> `!pip install git+https://github.com/<usuari>/cell-sentence-lab`

---
"""

BOOT = '''# --- arrencada: instal·la el paquet cellsentence, que viatja empaquetat aquí dins ---
# Aquesta cel·la es pot plegar. El quadern de debò comença a la següent.
import base64, importlib, pathlib, site, subprocess, sys

PAQUET = """\\
{blob}"""

def arrenca():
    importlib.invalidate_caches()
    try:
        import cellsentence  # noqa: F401
        return "ja hi era"
    except ImportError:
        pass
    ruta = pathlib.Path("/tmp/{wheel}")
    ruta.write_bytes(base64.b64decode(PAQUET))
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(ruta)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("No s'ha pogut instal.lar el paquet:\\n"
                         + (r.stderr or r.stdout)[-2000:])
    importlib.invalidate_caches()
    try:
        for d in list(site.getsitepackages()) + [site.getusersitepackages()]:
            if d not in sys.path:
                sys.path.insert(0, d)
    except Exception:
        pass
    return "instal.lat"

estat = arrenca()
import cellsentence
from importlib.metadata import version
print(f"{dist} {{version('{dist}')}} - {{estat}}")
print("moduls disponibles:", ", ".join(cellsentence.__all__))
'''


def cell(kind: str, text: str) -> dict:
    lines = text.split("\n")
    out = {"cell_type": kind, "metadata": {},
           "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}
    if kind == "code":
        out["outputs"] = []
        out["execution_count"] = None
    return out


def main(wheel: pathlib.Path, dest: pathlib.Path) -> None:
    blob = "\n".join(textwrap.wrap(
        base64.b64encode(wheel.read_bytes()).decode(), 100))
    # The distribution name on PyPI is not the import name; version()
    # needs the first, so it is read off the wheel rather than guessed.
    dist = wheel.name.split('-')[0].replace('_', '-')
    boot = BOOT.format(blob=blob, wheel=wheel.name, dist=dist)
    dest.mkdir(parents=True, exist_ok=True)
    root = pathlib.Path(__file__).resolve().parent.parent
    made = 0
    for f in sorted((root / "notebooks").glob("*.ipynb")):
        nb = json.loads(f.read_text())
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                c["outputs"] = []
                c["execution_count"] = None
        nb["cells"] = [cell("markdown", INTRO), cell("code", boot)] + nb["cells"]
        nb.setdefault("metadata", {})["colab"] = {"provenance": [], "toc_visible": True}
        nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "name": "python3"}
        (dest / f"colab_{f.name}").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
        made += 1
    print(f"{made} notebooks written to {dest}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
