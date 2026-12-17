"""Check the page's band and reliability threshold against the Python model.

The page carries its own copy of the model so that it runs with no network and
no libraries. A copy is a place for the two to drift apart, so it is checked
rather than trusted: every slider combination, every period, both edges of the
band, and the computed threshold.
"""
from __future__ import annotations

import itertools
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from cellsentence.regimen import Regimen, trajectory
from cellsentence.repair import RepairParams

WEB = Path(__file__).resolve().parent.parent / "web"
PAGE = WEB / "regim-complet.ca.html"
PAGE_DET = WEB / "llindar-deteccio.ca.html"
ONE_CELL = 1e-9
DOSES = [3.0, 5.0, 8.0, 10.5, 12.0, 16.0]
FRACS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
MAINTS = ["none", "parp", "hr_independent"]


def js_model(page: str) -> str:
    start = page.index("const FEASIBLE = [")
    end = page.index("// ---8<--- FI MODEL")
    return page[start:end]


def js_model_with_cycles(page: str) -> str:
    """The model block plus the cycles-panel block, which sits after it."""
    start = page.index("const FEASIBLE = [")
    end = page.index("// ---8<--- FI TANDES")
    return page[start:end]


def run_js(model: str, cases: list[tuple[float, float, str]]) -> list[dict]:
    script = model + """
const out = [];
for (const [dosi, frac, mant] of CASOS){
  const b = banda(frac, dosi, mant);
  out.push({lo: Array.from(b.lo), hi: Array.from(b.hi), med: Array.from(b.med),
            T: llindarFiabilitat(b), n: b.n});
}
console.log(JSON.stringify(out));
"""
    script = "const CASOS = " + json.dumps(cases) + ";\n" + script
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "check.js"
        f.write_text(script)
        r = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    return json.loads(r.stdout)


def feasible_from_page(model: str) -> list[tuple[float, ...]]:
    raw = re.search(r"const FEASIBLE = \[(.*?)\];", model, re.S).group(1)
    return [tuple(float(x) for x in m.split(","))
            for m in re.findall(r"\[([^\]]+)\]", raw)]


def python_band(frac: float, dose: float, maint: str, sets) -> dict:
    reg = Regimen(dose_per_cycle=dose, maintenance=maint)
    rows = []
    for vhr, valt, km, lethal in sets:
        p = RepairParams(v_hr=vhr, v_alt=valt, km=km, lethal_scale=lethal)
        rows.append(trajectory(frac, reg, params=p)["burden"])
    a = np.clip(np.asarray(rows), ONE_CELL, None)
    lo, hi, med = a.min(0), a.max(0), np.median(a, 0)
    T = None
    for i in range(a.shape[1]):
        if lo[i] <= ONE_CELL and hi[i] > 1.0:
            T = i
            break
    return {"lo": lo, "hi": hi, "med": med, "T": T}


def check_cycles(sets) -> int:
    """The cycles panel: every cycle count, every metric, both edges and median.

    This panel answers "how many rounds of platinum", which is the question a
    reader is most likely to act on, so it is the one worth checking hardest.
    """
    model = js_model_with_cycles(PAGE.read_text())
    cases = [(d, f, m, k)
             for d in (3.0, 6.0, 8.0, 12.0)
             for f in (1e-4, 1e-2)
             for m in ("none", "parp", "hr_independent")
             for k in ("b24", "b36", "nadir", "visible")]
    script = ("const CASOS = " + json.dumps(cases) + ";\n" + model + """
const out = [];
for (const [dosi, frac, mant, clau] of CASOS){
  const files = perTandes(frac, dosi, mant, clau);
  out.push(files.map(f => [f.n, f.lo, f.hi, f.med]));
}
console.log(JSON.stringify(out));
""")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "cyc.js"
        f.write_text(script)
        r = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    js = json.loads(r.stdout)

    from cellsentence.regimen import PLATINUM_TOXICITY_PER_UNIT_DOSE as TPD

    def metric(burden: np.ndarray, key: str) -> float:
        if key == "b24":
            return float(burden[24])
        if key == "b36":
            return float(burden[36])
        if key == "nadir":
            return float(burden.min())
        i = int(np.argmin(burden))
        after = np.flatnonzero(burden[i:] >= 0.01)
        return float(i + after[0]) if after.size else float(len(burden))

    worst, bad, points = 0.0, [], 0
    for (dose, frac, maint, key), got in zip(cases, js):
        d = min(dose, 12.0)
        tox = d * TPD
        max_c = int(1.0 / tox + 1e-9)
        assert len(got) == max_c + 1, (dose, len(got), max_c + 1)
        reg = Regimen(dose_per_cycle=dose, maintenance=maint)
        for n, lo_js, hi_js, med_js in got:
            vals = []
            for vhr, valt, km, lethal in sets:
                rp = RepairParams(v_hr=vhr, v_alt=valt, km=km, lethal_scale=lethal)
                b = trajectory(frac, reg, params=rp,
                               platinum_allowance=n * tox + 1e-9)["burden"]
                vals.append(metric(np.clip(b, ONE_CELL, None), key))
            a = np.sort(np.asarray(vals, float))
            want = (a[0], a[-1], float(np.median(a)))
            for g, w in zip((lo_js, hi_js, med_js), want):
                points += 1
                rel = abs(g - w) / max(abs(w), 1e-300)
                worst = max(worst, rel)
                if rel > 1e-9:
                    bad.append((dose, frac, maint, key, n, g, w, rel))
    print(f"\ncycles panel -- values compared: {points}")
    print(f"cycles panel -- largest relative error: {worst:.3e}")
    if bad:
        print(f"FAIL: {len(bad)} values disagree")
        for row in bad[:10]:
            print("   ", row)
        return 1
    print("OK: the cycles panel matches the Python model")
    return 0


def check_detection(sets) -> int:
    """The same check for the detection-threshold page's envelope."""
    from cellsentence.repair import simulate_reversion

    model = js_model(PAGE_DET.read_text())
    fracs = [1e-4, 1e-3, 1e-2, 1e-1]
    cases = [(d, c) for d in (0.0, 2.0, 4.0, 8.0, 12.0) for c in (0, 3, 6, 12, 24)]
    script = ("const CASOS = " + json.dumps(cases) + ";\nconst FRACS = "
              + json.dumps(fracs) + ";\n" + model + """
const out = [];
for (const [dosi, cicles] of CASOS)
  for (const f of FRACS){
    const e = envoltant(f, dosi, cicles);
    out.push({lo: Array.from(e.lo), hi: Array.from(e.hi), med: Array.from(e.med)});
  }
console.log(JSON.stringify(out));
""")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "det.js"
        f.write_text(script)
        r = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    js = json.loads(r.stdout)

    worst, bad, points, k = 0.0, [], 0, 0
    for dose, cycles in cases:
        for frac in fracs:
            rows = []
            for vhr, valt, km, lethal in sets:
                rp = RepairParams(v_hr=vhr, v_alt=valt, km=km, lethal_scale=lethal)
                rows.append(simulate_reversion(frac, dose, n_cycles=cycles,
                                               params=rp)["burden"])
            a = np.clip(np.asarray(rows), ONE_CELL, None)
            want = {"lo": a.min(0), "hi": a.max(0), "med": np.median(a, 0)}
            got = js[k]; k += 1
            for key in ("lo", "hi", "med"):
                x_ = np.asarray(got[key], float); y_ = np.asarray(want[key], float)
                if x_.shape != y_.shape:
                    bad.append((dose, cycles, frac, key, "shape")); continue
                rel = np.max(np.abs(x_ - y_) / np.maximum(np.abs(y_), 1e-300))
                points += x_.size
                worst = max(worst, float(rel))
                if not np.allclose(x_, y_, rtol=1e-9, atol=0.0):
                    bad.append((dose, cycles, frac, key, float(rel)))
    print(f"\ndetection page -- points compared: {points}")
    print(f"detection page -- largest relative error: {worst:.3e}")
    if bad:
        print(f"FAIL: {len(bad)} series disagree")
        for row in bad[:10]:
            print("   ", row)
        return 1
    print("OK: the detection page's envelope matches the Python model")
    return 0


def main() -> int:
    page = PAGE.read_text()
    model = js_model(page)
    sets = feasible_from_page(model)
    print(f"parameter sets embedded in the page: {len(sets)}")

    cases = [(d, f, m) for d, f, m in itertools.product(DOSES, FRACS, MAINTS)]
    print(f"cases: {len(cases)}  ({len(cases) * len(sets)} trajectories each side)")
    js = run_js(model, cases)

    worst, bad, t_mismatch, points = 0.0, [], [], 0
    for (d, f, m), got in zip(cases, js):
        want = python_band(f, d, m, sets)
        if got["T"] != want["T"]:
            t_mismatch.append((d, f, m, got["T"], want["T"]))
        for key in ("lo", "hi", "med"):
            a = np.asarray(got[key], float)
            b = np.asarray(want[key], float)
            if a.shape != b.shape:
                bad.append((d, f, m, key, "shape"))
                continue
            denom = np.maximum(np.abs(b), 1e-300)
            rel = np.max(np.abs(a - b) / denom)
            points += a.size
            worst = max(worst, float(rel))
            if not np.allclose(a, b, rtol=1e-9, atol=0.0):
                bad.append((d, f, m, key, float(rel)))

    print(f"points compared: {points}")
    print(f"largest relative error: {worst:.3e}")
    print(f"threshold mismatches: {len(t_mismatch)}")
    for row in t_mismatch[:10]:
        print("   ", row)
    if bad:
        print(f"FAIL: {len(bad)} series disagree")
        for row in bad[:10]:
            print("   ", row)
        return 1
    if t_mismatch:
        print("FAIL: the computed threshold differs between page and model")
        return 1
    print("OK: the page's band and threshold match the Python model")
    return check_detection(sets) or check_cycles(sets)


if __name__ == "__main__":
    sys.exit(main())
