"""
Time one max search over the dual constraints (one row-generation call) three ways:

  brute force   every stratum row in one numpy expression over precomputed
                indices (building the indices is not timed)
  z3 plan       decompose.py: z3 + planner once (column "plan s"), then numpy
                evaluates the plan at each lam and returns every reduced row
                with its maximising stratum
  handcrafted   the max trick derived by hand:
                  iv   for each (y0, y1):  sum_z max(lam[z,0,y0], lam[z,1,y1]) - c[y0,y1]
                  ev   sum_x max_d [ max_y (lam[x,d,y] - c[x,d,y]) + C[x,d] ] - sum C,
                       C[x,d] = min_y c[x,d,y]          (2|X||D||Y| work)
                  med  the |M|^2 aggregated rows of the reduced dual in
                       Data/Mediate Analysis/reduced_dual_solver.py
                the lam-independent tables (c, C) are precomputed, as are the z3
                plan's; only the value of the max is returned

All three are checked to agree on max_v [(A^T lam)_v - c_v] + lam_0.  Data come
from the generators in Data/ (bin centres as Y values, P(X) as the weights in ev).

    python -m Z3.bench_decompose_all --examples iv ev        # the paper's IV and EV
    python -m Z3.bench_decompose_all --examples iv --sizes 2 4 6 8
    python -m Z3.bench_decompose_all --examples med          # mediation, kM = 2
    python -m Z3.bench_decompose_all --examples iv ev --plot-only   # redraw from CSVs
"""
import argparse
import csv
import importlib.util
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]

from decompose import CausalModel  # noqa: E402

OUT = os.path.join(HERE, "bench_results")


def load_file(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *parts))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def per_call(fn, min_time=0.2):
    """Seconds per call of fn, repeated until min_time has passed."""
    reps = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        dt = time.perf_counter() - t0
        if dt >= min_time:
            return dt / reps
        reps *= 4


# ---------------------------------------------------------------------------
# the examples: (model, query, handcrafted max at x = [lam..., lam_0])
# ---------------------------------------------------------------------------

def iv(k):
    from Z3.run_iv import load_iv
    _, edges, _ = load_iv(k)
    yv = (edges[:-1] + edges[1:]) / 2
    m = CausalModel("Z->T, T->Y, T<->Y", {"Z": k, "T": 2, "Y": k}, values={"Y": yv})
    q = m.E("Y", do={"T": 1}) - m.E("Y", do={"T": 0})
    c = yv[None, :] - yv[:, None]                             # c[y0, y1] = y1 - y0

    def hand(x):                                              # lam[z, t, y]
        lam = x[:-1].reshape(k, 2, k)
        h = np.maximum(lam[:, 0, :, None], lam[:, 1, None, :]).sum(axis=0) - c
        return h.max() + x[-1]
    return m, q, hand


def ev(k):
    lp = load_file("ev_lp", "Data", "Edu_vs_Voting", "LP_construction.py")
    data, _, _ = lp.generate_data_EV(10000, tau=0.5, seed=2020)
    P, _, y_bins = lp.empirical_distribution_EV(data, k, k)
    px, yc = P.sum(axis=(1, 2)), lp.bin_centers(y_bins)
    m = CausalModel("X->D, X->Y, D->Y, D<->Y", {"X": k, "D": 2, "Y": k},
                    values={"Y": yc}, p_exog=px)
    q = m.E("Y", do={"D": 1}) - m.E("Y", do={"D": 0})
    c = px[:, None, None] * np.stack([-yc, yc])[None]         # c[x, d, y]
    C = c.min(axis=2)                                          # C[x, d]
    C_sum = C.sum()

    def hand(x):                                              # lam[x, d, y]
        lam = x[:-1].reshape(k, 2, k)
        return ((lam - c).max(axis=2) + C).max(axis=1).sum() - C_sum + x[-1]
    return m, q, hand


def med(kY, kM=2):
    mod = load_file("med_data", "Data", "Mediate Analysis", "reduced_dual_solver.py")
    p0, p1, vY, _ = mod.make_data(kM, kY)
    m = CausalModel("D->M, M->Y, D->Y, M<->Y", {"D": 2, "M": kM, "Y": kY},
                    values={"Y": vY}, regimes=[(), ("M",)])
    q = (m.E("Y", do={"D": 0, "M": m.cf("M", do={"D": 1})})
         - m.E("Y", do={"D": 0, "M": m.cf("M", do={"D": 0})}))
    blk, off = 2 * kM * kY, ~np.eye(kM, dtype=bool)

    def hand(x):
        """The rows of reduced_dual (lower bound) at the epigraph optimum."""
        lam0, lam1 = x[:blk].reshape(2, kM, kY), x[blk:2 * blk].reshape(2, kM, kY)
        s1, s0 = lam1[1].max(1), lam1[0].max(1)
        u1, u0 = (lam1[1] + lam0[1]).max(1), (lam1[0] + lam0[0]).max(1)
        p, n = (lam1[0] + lam0[0] + vY).max(1), (lam1[0] - vY).max(1)
        S1, S0 = s1.sum(), s0.sum()
        H = (u1 - s1 + S1)[None, :] + p[:, None] + n[None, :] + S0 - s0[:, None] - s0[None, :]
        Hd = (u1 - s1 + S1) + (u0 - s0 + S0)                  # m0 == m1
        H = np.where(off, H, np.diag(Hd))                     # H[m0, m1]
        return H.max() + x[-1]
    return m, q, hand


EXAMPLES = {
    "iv": dict(title="IV", build=iv, sizes=range(2, 17), dims=("kz", "ky"),
               shape=lambda s: (s, s), axis="$k_z = k_y = k$",
               plan=("(3kz + 2) ky^2", lambda a, b: (3 * a + 2) * b * b),
               brute=("2^kz ky^2 (kz + 2)", lambda a, b: 2 ** a * b * b * (a + 2))),
    "ev": dict(title="Education-voting", build=ev, sizes=range(2, 11), dims=("kx", "ky"),
               shape=lambda s: (s, s), axis="$k_x = k_y = k$",
               plan=("kx (6 ky + 7)", lambda a, b: a * (6 * b + 7)),
               brute=("3 kx 2^kx ky^(2 kx)", lambda a, b: 3 * a * 2 ** a * b ** (2 * a))),
    "med": dict(title="Mediation", build=med, sizes=range(2, 17), dims=("kM", "kY"),
                shape=lambda s: (2, s), axis="$k_y$  ($k_m = 2$)",
                plan=("13 kM kY + 2 kM^3 + kM^2 + kM",
                      lambda a, b: 13 * a * b + 2 * a ** 3 + a * a + a),
                brute=("(2 kM + 4) kM^2 kY^(2 kM)",
                       lambda a, b: (2 * a + 4) * a * a * b ** (2 * a))),
}


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------

def measure(name, size, max_brute):
    m, q, hand = EXAMPLES[name]["build"](size)
    t0 = time.perf_counter()
    dec = m.decompose(q)
    a, b = EXAMPLES[name]["shape"](size)
    r = {"example": name, "size": size, "a": a, "b": b, "strata": dec.n_strata,
         "reduced": dec.n_reduced, "plan_s": time.perf_counter() - t0,
         "z3_queries": dec.z3_queries, "lookups": dec.lookups,
         "brute_lookups": dec.n_strata * (dec.nnz + len(dec.spec.rhs_terms))}
    x = np.random.default_rng(0).standard_normal(m.n_obs + 1)
    best = dec.rows(x).h.max()
    assert abs(hand(x) - best) < 1e-9, f"{name} {size}: handcrafted {hand(x)} vs z3 {best}"
    r["dec_ms"] = 1e3 * per_call(lambda: dec.rows(x))
    r["hand_ms"] = 1e3 * per_call(lambda: hand(x))
    r["brute_ms"] = None
    if dec.n_strata <= max_brute:
        _, idx, rhs = dec.enumerate()
        brute = lambda: (x[idx].sum(axis=1) + x[-1] - rhs).max()  # noqa: E731
        assert abs(brute() - best) < 1e-9
        r["brute_ms"] = 1e3 * per_call(brute)
    return r, dec, m


def steps(dec):
    """Lookups of each step of one max search: [(step, detail, lookups)]."""
    nm, out = dec.names, []
    for nd in dec.nodes:
        if nd.kind == "max":
            for v, inputs, joint in nd.steps:
                out.append((f"max out {nm[v]}", f"{len(inputs)} term(s) over "
                            f"({', '.join(nm[i] for i in joint)})", len(inputs) * dec.size(joint)))
            n = max(1, len(nd.leftover))
            out.append((f"add up per ({', '.join(nm[i] for i in nd.core)})",
                        f"{n} term(s) x {dec.size(nd.core)} values", n * dec.size(nd.core)))
        else:
            out.append((f"pin {nm[nd.var]}" if nd.kind == "pin" else "split",
                        f"{nd.own} values" if nd.kind == "pin" else f"{nd.own} parts", nd.own))
    return out


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------

def num(v):
    return f"{v:d}" if v < 10 ** 12 else f"{v:.2e}"


def table(name, rows, dec, m):
    """The bench_decompose.py table, a handcrafted column added, and the steps
    of one max search at the largest size."""
    ex, (d1, d2) = EXAMPLES[name], EXAMPLES[name]["dims"]
    lines = [f"{ex['title']}", "",
             f"{d1:>3} {d2:>3} {'strata':>12} {'reduced':>8} {'lookups':>8} "
             f"{'brute lookups':>14} {'dec ms':>8} {'hand ms':>8} {'brute ms':>9} "
             f"{'speed-up':>9} {'plan s':>7}"]
    for r in rows:
        if r["brute_ms"] is not None:
            b = f"{r['brute_ms']:9.3f} {r['brute_ms'] / r['dec_ms']:8.1f}x"
        else:
            b = f"{'skipped':>9} {'':>9}"
        lines.append(f"{r['a']:3d} {r['b']:3d} {num(r['strata']):>12} {r['reduced']:8d} "
                     f"{r['lookups']:8d} {num(r['brute_lookups']):>14} {r['dec_ms']:8.3f} "
                     f"{r['hand_ms']:8.3f} {b} {r['plan_s']:7.2f}")

    r = rows[-1]
    groups = {}
    for step, detail, n in steps(dec):
        key = step, detail
        for e in m.exo:                                   # one line per value of an
            key = tuple(re.sub(rf"\b{e}=\d+", f"{e}={e.lower()}", s) for s in key)
        key += (n,)                                       # exogenous variable
        groups[key] = groups.get(key, 0) + 1
    lines += ["", f"steps of one max search at {d1}={r['a']}, {d2}={r['b']}:"]
    for (step, detail, n), count in groups.items():
        lines.append(f"  {count:4d} x {step:30s} {n:8d} lookups   {detail}")
    for label, (text, fn), got in [("decomposition", ex["plan"], r["lookups"]),
                                   ("brute force", ex["brute"], r["brute_lookups"])]:
        want = fn(r["a"], r["b"])
        check = "" if want == got else f"   (formula gives {num(want)})"
        lines.append(f"  {label + ':':14s} {num(got)} lookups = {text}{check}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------

SERIES = [("brute_ms", "brute_lookups", "brute force (every stratum)", "#f47230", "s"),
          ("dec_ms", "lookups", "z3 decomposition", "#257de0", "o"),
          ("hand_ms", None, "handcrafted max trick (paper)", "#00b894", "^")]
INK, MUTED, GRID = "#1f1f1e", "#52514e", "#e4e3df"


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 7})
    names = list(results)
    one_row = len(names) <= 2
    nrows, ncols = (1, 2 * len(names)) if one_row else (len(names), 2)
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, facecolor="white",
                             figsize=(7.0, 2.25 if one_row else 1.9 * len(names)))
    axes = axes.reshape(-1, 2)
    for (t_ax, l_ax), name in zip(axes, names):
        rows = results[name]
        xs = [r["size"] for r in rows]
        for time_key, look_key, label, color, marker in SERIES:
            done = [r for r in rows if r[time_key] is not None]
            style = dict(color=color, marker=marker, ms=3.5, lw=1.3,
                         markeredgecolor="white", markeredgewidth=0.5)
            t_ax.plot([r["size"] for r in done], [r[time_key] for r in done],
                      label=label, **style)
            if look_key:
                l_ax.plot(xs, [r[look_key] for r in rows], **style)
        for ax, what in [(t_ax, "ms per max search"), (l_ax, "lookups per max search")]:
            ax.set(yscale="log", facecolor="white")
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(xs[::2] if len(xs) > 9 else xs)
            ax.set_title(EXAMPLES[name]["title"], loc="left", color=INK, weight="bold")
            ax.set_ylabel(what, color=MUTED)
            ax.set_xlabel(EXAMPLES[name]["axis"], color=MUTED)
            ax.grid(True, color=GRID, lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(GRID)
            ax.tick_params(colors=MUTED, length=2)
            ax.tick_params(which="minor", length=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9 if one_row else 0.95), w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300)
    print(f"plot written to {path}.png and {path}.pdf")


def load_rows(outdir, name):
    """The rows of decompose_<name>.csv, with numbers parsed."""
    rows = []
    with open(os.path.join(outdir, f"decompose_{name}.csv")) as f:
        for r in csv.DictReader(f):
            rows.append({k: (None if v in ("", "None") else int(v) if v.lstrip("-").isdigit()
                             else float(v) if k != "example" else v) for k, v in r.items()})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--examples", nargs="+", choices=EXAMPLES, default=["iv", "ev"])
    p.add_argument("--sizes", type=int, nargs="+", help="default: per example")
    p.add_argument("--max-brute", type=int, default=2_000_000,
                   help="skip brute force above this many strata")
    p.add_argument("--outdir", default=OUT)
    p.add_argument("--plot-only", action="store_true",
                   help="redraw the figure from the CSVs of an earlier run")
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    tag = "_".join(args.examples)
    if args.plot_only:
        return plot({name: load_rows(args.outdir, name) for name in args.examples},
                    os.path.join(args.outdir, f"decompose_{tag}"))

    results, text = {}, []
    for name in args.examples:
        m, q, _ = EXAMPLES[name]["build"](2)        # warm up z3 before timing
        m.decompose(q)
        rows = []
        for size in args.sizes or EXAMPLES[name]["sizes"]:
            r, dec, m = measure(name, size, args.max_brute)
            rows.append(r)
            print(f"  {name} size={size:2d} done (plan {r['plan_s']:.2f}s)", flush=True)
        results[name] = rows
        text.append(table(name, rows, dec, m))
        print("\n" + text[-1] + "\n", flush=True)
        with open(os.path.join(args.outdir, f"decompose_{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(args.outdir, f"decompose_{tag}_tables.txt"), "w") as f:
        f.write("\n\n\n".join(text) + "\n")
    plot(results, os.path.join(args.outdir, f"decompose_{tag}"))


if __name__ == "__main__":
    main()
