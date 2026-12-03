from __future__ import annotations
 
import itertools
import json
import sys
import time
from fractions import Fraction as F
 
import z3
 
from dual_max_trick import DualSearch, Model, World, _num, _or, ate
 
KX = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25]
KY = [2, 5, 10, 15, 20, 25]
BRUTE_MAX_STRATA = 3_000_000  # brute force is run only up to this many strata
OUT = "results.jsonl"
 
 
def model(kx, ky, kind="iv"):
    """kind="iv": Z -> X -> Y, X <-> Y.
    kind="zy": Z -> X -> Y, Z -> Y, X <-> Y; Y(x) then depends on Z, so the ATE averages
    over P(Z) = (1/2, 1/2)."""
    edges = [("Z", "X"), ("X", "Y")] + ([("Z", "Y")] if kind == "zy" else [])
    m = Model({"Z": 2, "X": kx, "Y": ky}, edges, [("X", "Y")],
              values={"Y": [F(2 * j + 1, 2 * ky) for j in range(ky)]})
    return m, ate("X", "Y", hi=kx - 1, lo=0, pz=[F(1, 2)] * 2 if kind == "zy" else None)
 
 
def sat_revealed(s, k, sigma):
    """Z3 SAT: does changing only k change an observed cell, for some completion of σ?"""
    k2 = z3.Int(str(s.var[k]) + "'")
    env_a = s._env(sigma)
    a, b = World(s.m, env_a), World(s.m, {**env_a, k: k2})
    sol = z3.Solver()
    sol.add(s._dom([c for c in s.m.coords if c not in sigma]))
    sol.add(k2 >= 0, k2 < s.m.card[k[0]], k2 != s.var[k])
    sol.add(_or(oa != ob for z in s.m.Z for oa, ob in zip(a.factual(z), b.factual(z))))
    return sol.check() == z3.sat
 
 
def z3_component(m, obj, sense="lower"):
    s = DualSearch(m, obj, sense)
    up = [c for c in m.coords if c[0] != m.latent[-1]]   # x⃗(0), x⃗(1)
    out = [c for c in m.coords if c[0] == m.latent[-1]]  # y⃗(0), ..., y⃗(k_x-1)
    t = dict(sat=0.0, unsat=0.0, opt=0.0)
    n_calls = dict(sat=0, unsat=0, opt=0)
 
    t0 = time.perf_counter()
    assert all(sat_revealed(s, k, {}) for k in up)       # upstream coordinates are revealed
    t["sat"] += time.perf_counter() - t0
    n_calls["sat"] += len(up)
 
    shapes = []
    for vals in itertools.product(*(range(m.card[c[0]]) for c in up)):
        sigma = dict(zip(up, vals))
        t0 = time.perf_counter()
        R = [k for k in out if sat_revealed(s, k, sigma)]
        Fr = [k for k in out if k not in R]
        t1 = time.perf_counter()
        t["sat"] += t1 - t0
        n_calls["sat"] += len(out)
        c = s.obj(World(m, s._env(sigma)))
        best = {k: 0 for k in Fr}
        if Fr and z3.is_expr(c):
            zero = lambda ks: [(s.var[k], z3.IntVal(0)) for k in ks]  # noqa: E731
            c_r0 = z3.substitute(c, zero(R))
            sol = z3.Solver()
            sol.add(s._dom(R + Fr))
            sol.add(c + z3.substitute(c, zero(R + Fr)) != c_r0 + z3.substitute(c, zero(Fr)))
            assert sol.check() == z3.unsat                # c splits between R and F
            t2 = time.perf_counter()
            t["unsat"] += t2 - t1
            n_calls["unsat"] += 1
            best = s._optimize(c_r0, Fr)
            t["opt"] += time.perf_counter() - t2
            n_calls["opt"] += 1
        shapes.append((sigma, R, Fr, best))
    return shapes, t, n_calls
 
 
def brute_force(m, obj, sense="lower"):
    pick = min if sense == "lower" else max
    rows = {}
    for s in itertools.product(*(range(m.card[v]) for v, _ in m.coords)):
        w = World(m, dict(zip(m.coords, s)))
        sig = tuple(w.factual(z) for z in m.Z)
        c = obj(w)
        rows[sig] = pick(rows[sig], c) if sig in rows else c
    return rows
 
 
def rows_from_z3(m, obj, shapes):
    """Expand the Z3 output into explicit rows (untimed; only for the equality check)."""
    rows = {}
    for sigma, R, Fr, best in shapes:
        for vals in itertools.product(*(range(m.card[k[0]]) for k in R)):
            w = World(m, {**sigma, **dict(zip(R, vals)), **best})
            rows[tuple(w.factual(z) for z in m.Z)] = _num(obj(w))
    return rows
 
 
def run_one(kx, ky, out=OUT, brute_max=BRUTE_MAX_STRATA, kind="iv"):
    m, obj = model(kx, ky, kind)
    t0 = time.perf_counter()
    shapes, t, n_calls = z3_component(m, obj)
    rec = dict(kx=kx, ky=ky, strata=m.n_strata, shapes=len(shapes),
               z3_s=time.perf_counter() - t0, z3_sat_s=t["sat"], z3_unsat_s=t["unsat"],
               z3_opt_s=t["opt"], z3_calls=n_calls, brute_s=None, agree=None)
    if m.n_strata <= brute_max:
        t0 = time.perf_counter()
        bf = brute_force(m, obj)
        rec["brute_s"] = time.perf_counter() - t0
        rec["agree"] = bf == rows_from_z3(m, obj, shapes)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"k_x={kx:2d} k_y={ky:2d} strata={m.n_strata:.2e} z3={rec['z3_s']:7.2f}s "
          f"(sat {t['sat']:.2f}, unsat {t['unsat']:.2f}, opt {t['opt']:.2f}) "
          f"brute={'-' if rec['brute_s'] is None else f'{rec['brute_s']:.2f}s'} "
          f"agree={rec['agree']}", flush=True)
 
 
def _ks(vals):  # "2-20" -> 2..20, "4" -> 4
    out = []
    for v in vals:
        a, _, b = v.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out
 
 
if __name__ == "__main__":
    import argparse
 
    ap = argparse.ArgumentParser(description="isolated Z3 component vs brute-force loop")
    ap.add_argument("--kx", nargs="+", default=[str(k) for k in KX], help="e.g. 2-20 or 2 5 10")
    ap.add_argument("--ky", nargs="+", default=[str(k) for k in KY], help="e.g. 2 3 4")
    ap.add_argument("--out", default=OUT, help="results file (appended to)")
    ap.add_argument("--brute-max", type=float, default=BRUTE_MAX_STRATA,
                    help="run brute force only up to this many strata")
    ap.add_argument("--model", choices=["iv", "zy"], default="iv",
                    help="iv: Z->X->Y, X<->Y;  zy: also Z->Y")
    ap.add_argument("--plot", action="store_true", help="draw runtime.png from results.jsonl")
    a = ap.parse_args()
    if a.plot:
        import plot_runtime  # noqa: F401
    else:
        for ky in _ks(a.ky):
            for kx in _ks(a.kx):
                run_one(kx, ky, a.out, a.brute_max, a.model)