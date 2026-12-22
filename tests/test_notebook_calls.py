"""Check every notebook call against the real signature, before a GPU run does.

Three calls in the GPU notebooks were wrong in a row: a module function called
as a method, a missing dependency, and a required keyword-only argument left
out. Each failed only on a T4, the last one after a 15.5 GB download and a
minute of weight loading. Reading the signature by hand caught one and missed
the others, so this reads them all.

It is static: it never imports torch and never loads a model, so it runs in CI
on a CPU in a second. It cannot catch a wrong *value*, only a call that the
function would reject outright, which is the class of error that cost the time.
"""
from __future__ import annotations

import ast
import inspect
import json
import pathlib

import pytest

import cellsentence
from cellsentence import audit, invariance, mocks, prompts, sentences

NOTEBOOKS = sorted(pathlib.Path("notebooks").glob("*.ipynb"))
MODULES = {"audit": audit, "invariance": invariance, "mocks": mocks,
           "prompts": prompts, "sentences": sentences}


def _cellgemma():
    """cellgemma imports torch lazily, so its signatures are readable here."""
    from cellsentence import cellgemma
    return cellgemma


def _trees(nb_path: pathlib.Path):
    """Parse each code cell on its own, skipping what is not a whole program.

    Cells are not one file: one may open a `try` that the next closes, and a
    notebook is free to do that. Joining them and parsing once fails on such a
    pair for reasons that have nothing to do with the calls. Stripping `%` and
    `!` from the joined text is worse still: it eats the per-cent in a format
    spec like {x:.1%} and corrupts working code into a syntax error.
    """
    nb = json.loads(nb_path.read_text())
    out, skipped = [], 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        lines = [l for l in "".join(c["source"]).split("\n")
                 if not l.lstrip().startswith(("!", "%"))]
        try:
            out.append(ast.parse("\n".join(lines)))
        except SyntaxError:
            skipped += 1  # a fragment, or a cell this check cannot read
    return out, skipped


def _imported_names(trees) -> dict:
    """Map each name to the function the notebook actually imported.

    `build_prompt` exists in two modules with incompatible signatures:
    prompts.build_prompt takes three positional arguments, invariance's takes
    keyword-only ones. Searching the modules in a fixed order resolves it to
    whichever comes first and reports every correct call in the other style as
    an error. A check that cries wolf is worse than none, so the name is
    resolved by the notebook's own import.
    """
    out: dict = {}
    mods = dict(MODULES)
    mods["cellgemma"] = _cellgemma()
    for tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if not node.module.startswith("cellsentence"):
                continue
            tail = node.module.rpartition(".")[2]
            mod = mods.get(tail) or (cellsentence if tail == "cellsentence" else None)
            if mod is None:
                continue
            for a in node.names:
                f = getattr(mod, a.name, None)
                if f is not None and (inspect.isfunction(f) or inspect.isclass(f)):
                    out[a.asname or a.name] = f
    return out


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_every_call_matches_its_signature(nb):
    trees, skipped = _trees(nb)
    assert trees, f"{nb.name}: no code cell could be read"
    imported = _imported_names(trees)

    problems: list[str] = []
    for node in [n for tree in trees for n in ast.walk(tree)]:
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = (fn.attr if isinstance(fn, ast.Attribute)
                else fn.id if isinstance(fn, ast.Name) else None)
        if name is None:
            continue
        target = imported.get(name)
        if target is None:
            continue  # not imported from this package, or not resolvable
        try:
            sig = inspect.signature(target)
        except (ValueError, TypeError):
            continue

        given_kw = {k.arg for k in node.keywords if k.arg}
        has_star = any(k.arg is None for k in node.keywords)
        n_pos = len(node.args)
        if isinstance(fn, ast.Attribute):
            n_pos += 1  # bound method: self is implicit

        params = list(sig.parameters.values())
        if any(p.kind is p.VAR_POSITIONAL for p in params) or has_star:
            continue

        pos_ok = [p for p in params
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if n_pos > len(pos_ok):
            problems.append(
                f"{name}(): {n_pos} positional arguments, takes {len(pos_ok)}")
            continue

        supplied = {p.name for p in pos_ok[:n_pos]} | given_kw
        missing = [p.name for p in params
                   if p.default is inspect.Parameter.empty
                   and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                   and p.name not in supplied and p.name != "self"]
        if missing:
            problems.append(f"{name}(): missing {', '.join(missing)}")

        unknown = given_kw - set(sig.parameters)
        if unknown and not any(p.kind is p.VAR_KEYWORD for p in params):
            problems.append(f"{name}(): unknown argument {', '.join(sorted(unknown))}")

    assert not problems, f"{nb.name}:\n  " + "\n  ".join(problems)


def test_the_check_would_have_caught_the_real_failure():
    # run_battery(predict) with no context is what failed on the T4 after the
    # download. If this stops failing, the check above has stopped working.
    sig = inspect.signature(invariance.run_battery)
    ctx = sig.parameters["context"]
    assert ctx.kind is ctx.KEYWORD_ONLY
    assert ctx.default is inspect.Parameter.empty


def test_make_invariance_predict_is_not_a_method():
    # The other real failure: called as runner.make_invariance_predict(...).
    from cellsentence.cellgemma import CellGemmaRunner
    assert not hasattr(CellGemmaRunner, "make_invariance_predict")
    assert callable(_cellgemma().make_invariance_predict)
