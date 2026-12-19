"""Three reference models with known behaviour, to check the battery itself.

A test battery you cannot fail is not measuring anything. These stand in for
the three outcomes it has to be able to tell apart:

``identity_reader``
    Answers from the molecule's identity: writing the same compound a
    different way changes nothing. It is the *weakest* thing that should pass,
    and its name says identity rather than chemistry on purpose. It hashes the
    InChIKey, so two different molecules get unrelated answers however close
    they are chemically — it recognizes the passport, not the face. Measured
    against Morgan similarity over the pairs here it scores r = -0.10: it
    orders them backwards. A model that reads *chemistry* is in ``graph``.

``character_reader``
    Answers from the characters of the SMILES string. Two spellings of one
    compound are two different compounds to it, and two unrelated compounds
    that happen to share substrings look related. This is what CellGemma did
    on a T4, and the battery must fail it on invariance.

``constant_model``
    Answers the same thing whatever it is asked. It is perfectly invariant,
    and that is exactly why invariance alone proves nothing. The battery must
    fail it on discrimination.

None of these is a simulation of any real model. They exist so that a passing
battery means something, and so that a change to the scoring cannot silently
turn the battery into something that approves everything.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

from .invariance import character_ngrams, inchikey

__all__ = ["GENES", "identity_reader", "character_reader", "constant_model"]

#: A vocabulary to rank. The names are arbitrary; only their identity matters.
GENES: tuple[str, ...] = tuple(f"GENE{i:04d}" for i in range(2000))


def _smiles_of(prompt: str) -> str:
    m = re.search(r"^SMILES: (.+)$", prompt, re.M)
    return m.group(1) if m else prompt


def _pick(seed: str, n: int) -> list[str]:
    """A deterministic ranked list from a seed string."""
    out, i = [], 0
    seen: set[str] = set()
    while len(out) < n:
        h = hashlib.sha256(f"{seed}:{i}".encode()).digest()
        idx = int.from_bytes(h[:4], "big") % len(GENES)
        gene = GENES[idx]
        if gene not in seen:
            seen.add(gene)
            out.append(gene)
        i += 1
    return out


def identity_reader(prompt: str, n: int = 200) -> Sequence[str]:
    """Answers from the InChIKey skeleton: the same compound, the same answer.

    Identity only. Chemically close molecules get unrelated answers, because a
    hash of one InChIKey says nothing about a hash of another. It passes the
    battery because the battery asks about identity, which is the point: the
    weakest model that should pass, passing.

    Falls back to the raw SMILES if RDKit is unavailable, which would make it
    behave like the character reader. The battery reports that case as a note
    rather than treating it as a pass.
    """
    smiles = _smiles_of(prompt)
    key = inchikey(smiles)
    return _pick(key.split("-")[0] if key else smiles, n)


def character_reader(prompt: str, n: int = 200) -> Sequence[str]:
    """Answers from the SMILES characters, so spelling changes the answer.

    Each 4-gram of the string contributes genes. Two strings that share
    n-grams share genes, which is how a text model comes to score an unrelated
    compound as similar and a rewritten one as unrelated.
    """
    smiles = _smiles_of(prompt)
    grams = sorted(character_ngrams(smiles, 4))
    if not grams:
        return _pick(smiles, n)
    out: list[str] = []
    seen: set[str] = set()
    per = max(1, n // len(grams) + 1)
    for gram in grams:
        for gene in _pick(gram, per):
            if gene not in seen:
                seen.add(gene)
                out.append(gene)
            if len(out) >= n:
                return out
    return out


def constant_model(prompt: str, n: int = 200) -> Sequence[str]:
    """Answers the same thing always: invariant, and useless.

    This is the model that a battery testing only invariance would approve.
    """
    return _pick("constant", n)
