"""
Find the max reduction of a latent-stratum dual with z3.

Each dual row belongs to a latent stratum v (one value per response function):

    sum_j lam[idx_j(v)] + lam_norm <= rhs(v)     for every v
    <=>  max_v [sum_j lam[idx_j(v)] - rhs(v)] + lam_norm <= 0

  1. z3 proves which variables each term depends on, also after fixing one
  2. the planner writes the max with PIN (one reduced constraint per value),
     SPLIT (max of a sum of independent parts = sum of maxes) and MAX OUT
  3. numpy evaluates the plan at any lam
  4. check() compares it with brute force over every stratum

    python decompose.py --example iv          # also: med, ev
    python decompose.py --dag "Z->X, X->Y, X<->Y" --card Z=3 X=2 Y=3 \\
                        --query "E[Y|do(X=1)] - E[Y|do(X=0)]"
"""
import argparse
import itertools
import re
from math import inf, prod
from types import SimpleNamespace as Node
from typing import NamedTuple

import numpy as np
import z3


def is_num(e):
    return z3.is_int_value(e) or z3.is_rational_value(e)


def flat_index(digits, sizes):
    """Row-major flat index of `digits` (ints or z3 expressions)."""
    flat = 0
    for i, (d, n) in enumerate(zip(digits, sizes)):
        flat = d if i == 0 else flat * n + d
    return flat


# ============================================================================
# the rows, written with z3
# ============================================================================

class StratumSpec:
    """Latent variables, lam terms (which lam a row reads) and rhs terms."""

    def __init__(self):
        self.vars, self.dom, self.names = [], [], []
        self.lam_terms, self.rhs_terms = [], []    # z3 index; (coef, z3 expr)
        self.table_facts = []                      # (f(i), value) of table()

    def var(self, name, size):
        """A latent choice with values 0 .. size-1."""
        self.vars.append(z3.Int(name))
        self.dom.append(int(size))
        self.names.append(name)
        return self.vars[-1]

    def pick(self, options, index):
        """options[index] for a symbolic index, as a chain of If's."""
        if not z3.is_expr(index):
            return options[int(index)]
        out = options[-1]
        for i in reversed(range(len(options) - 1)):
            out = z3.If(index == i, options[i], out)
        return out

    def table(self, name, values):
        """A numeric lookup name(i) = values[i]."""
        f = z3.Function(name, z3.IntSort(), z3.RealSort())
        self.table_facts += [(f(i), z3.RealVal(repr(float(v)))) for i, v in enumerate(values)]
        return f

    def lam(self, index):
        self.lam_terms.append(index if z3.is_expr(index) else z3.IntVal(int(index)))

    def rhs(self, expr, coef=1.0):
        """Add coef * expr to the rhs, one term per summand."""
        if not z3.is_expr(expr):
            expr = z3.RealVal(repr(float(expr)))
        args = expr.children()
        if z3.is_add(expr) or z3.is_sub(expr):
            for k, a in enumerate(args):
                self.rhs(a, -coef if z3.is_sub(expr) and k else coef)
        elif z3.is_app_of(expr, z3.Z3_OP_UMINUS):
            self.rhs(args[0], -coef)
        elif z3.is_mul(expr) and len(args) == 2 and any(map(is_num, args)):
            num, rest = args if is_num(args[0]) else args[::-1]
            self.rhs(rest, coef * float(num.as_fraction()))
        elif not (is_num(expr) and expr.as_fraction() == 0):
            self.rhs_terms.append((coef, expr))


# ============================================================================
# the decomposition
# ============================================================================

class Term:
    """A lam or rhs term: z3 expression, the variables it depends on, numpy table."""

    def __init__(self, kind, slot, coef, expr, scope):
        self.kind, self.slot, self.coef = kind, slot, coef      # slot: which lam term
        self.expr, self.scope, self.table = expr, scope, None

    def __str__(self):
        e = " ".join(str(self.expr).split())
        return f"lam[{e}]" if self.kind == "lam" else f"{-self.coef:+g}*{e}"


class Rows(NamedTuple):
    """One row per reduced constraint: value h = lam[idx].sum() - rhs (+ lam_norm),
    the maximising stratum (-1: variable unused) and the variables pinned in it."""
    h: np.ndarray
    idx: np.ndarray
    rhs: np.ndarray
    stratum: np.ndarray
    pinned: np.ndarray

    def best(self):
        i = int(self.h.argmax())
        return Rows(*(a[i:i + 1] for a in self))

    def __add__(self, other):          # two independent parts: each fills its own slots
        return Rows(self.h + other.h, np.maximum(self.idx, other.idx), self.rhs + other.rhs,
                    np.maximum(self.stratum, other.stratum), self.pinned | other.pinned)


class Decomposition:
    """z3 and planning run once, here; rows(x) / active(x) then evaluate the plan
    at any lam.  pin: variable names to pin first, overriding the planner."""

    def __init__(self, spec, pin=()):
        self.spec, self.vars, self.dom, self.names = spec, spec.vars, spec.dom, spec.names
        self.nnz, self.n_strata, self.z3_queries = len(spec.lam_terms), prod(spec.dom), 0

        self.const = [z3.IntVal(a) for a in range(max(self.dom))]
        self.shadow = [z3.Int(n + "'") for n in self.names]       # for depends()
        self.solver = z3.Solver()
        for v, s, d in zip(self.vars, self.shadow, self.dom):
            self.solver.add(0 <= v, v < d, 0 <= s, s < d)
        self.solver.add([f == val for f, val in spec.table_facts])
        self.var_at = {v.get_id(): i for i, v in enumerate(self.vars)}
        self._terms, self._fixed, self._nodes, self._alive = {}, {}, {}, []

        self.terms = ([self.term("lam", j, 1.0, e) for j, e in enumerate(spec.lam_terms)]
                      + [self.term("rhs", None, c, e) for c, e in spec.rhs_terms])
        self.root = self.plan(self.terms, forced=[self.names.index(p) for p in pin])
        self.nodes = self.walk(self.root)
        planned = [t for nd in self.nodes for t in getattr(nd, "terms", ())]
        tables = [self.tabulate(t) for t in planned]               # z3 -> numpy, once
        n_lam = 1 + max((int(a.max()) for a, t in zip(tables, planned) if t.kind == "lam"),
                        default=0)
        self.lookups = sum(nd.own for nd in self.nodes)
        self.n_reduced = len(self.rows(np.zeros(n_lam + 1)).h)

    def size(self, variables):
        return prod(self.dom[i] for i in variables)

    # -- 1. z3: what does each term depend on? ------------------------------

    def depends(self, expr, i):
        """Can changing variable i alone change expr?  One SAT query."""
        self.z3_queries += 1
        self.solver.push()
        self.solver.add(expr != z3.substitute(expr, (self.vars[i], self.shadow[i])))
        changed = self.solver.check() != z3.unsat        # 'unknown' counts as yes
        self.solver.pop()
        return changed

    def assign(self, expr, values):
        """expr with variables set to constants, then simplified (no solving)."""
        pairs = [(self.vars[i], self.const[a]) for i, a in values]
        if pairs:
            expr = z3.simplify(z3.substitute(expr, *pairs))
        if self.spec.table_facts and not is_num(expr):     # val_Y(2) -> its value
            expr = z3.simplify(z3.substitute(expr, *self.spec.table_facts))
        return expr

    def mentioned(self, expr):
        """Variables that occur in expr."""
        found, seen, todo = set(), set(), [expr]
        while todo:
            e = todo.pop()
            if e.get_id() not in seen:
                seen.add(e.get_id())
                if e.get_id() in self.var_at:
                    found.add(self.var_at[e.get_id()])
                todo += e.children()
        return sorted(found)

    def term(self, kind, slot, coef, expr):
        """The Term for expr, with its scope proved by z3 (cached)."""
        key = (kind, slot, coef, expr.get_id())
        if key not in self._terms:
            mentioned = self.mentioned(expr)
            scope = tuple(i for i in mentioned if self.depends(expr, i))
            unused = [(i, 0) for i in mentioned if i not in scope]
            clean = self.assign(expr, unused) if unused else expr
            self._alive += [expr, clean]         # z3 reuses ids of freed expressions
            self._terms[key] = self._terms.setdefault(
                (kind, slot, coef, clean.get_id()), Term(kind, slot, coef, clean, scope))
        return self._terms[key]

    def fix(self, t, i, a):
        """Term t with variable i fixed to a: z3 rewrites it and re-proves its scope."""
        if i not in t.scope:
            return t
        if (id(t), i, a) not in self._fixed:
            self._fixed[id(t), i, a] = self.term(t.kind, t.slot, t.coef,
                                                 self.assign(t.expr, [(i, a)]))
        return self._fixed[id(t), i, a]

    def tabulate(self, t):
        """t over its scope as a numpy table: the lam index it reads, or its rhs value."""
        if t.table is None:
            shape = [self.dom[i] for i in t.scope]
            t.table = np.empty(shape, np.int64 if t.kind == "lam" else float)
            for combo in np.ndindex(*shape):
                e = self.assign(t.expr, zip(t.scope, combo))
                if not is_num(e):
                    raise ValueError(f"{t} is not a number at {combo}: {e}")
                t.table[combo] = (e.as_long() if t.kind == "lam"
                                  else t.coef * float(e.as_fraction()))
        return t.table

    # -- 2. plan the max ------------------------------------------------------

    def plan(self, terms, budget=inf, forced=()):
        """Plan max over strata of sum(terms); None if it cannot beat budget."""
        if forced:                                             # pinned by the caller
            v = forced[0]
            return self.pin_node(v, [self.plan([self.fix(t, v, a) for t in terms],
                                               forced=forced[1:]) for a in range(self.dom[v])])
        kids, _ = self.plan_all(self.split(terms), self.plan_part, budget)     # SPLIT
        if kids is None or len(kids) == 1:
            return kids[0] if kids else None
        return self.node("sum", [frozenset(map(id, kids))], sum(k.cost for k in kids),
                         len(kids), any(k.has_vars for k in kids), kids=kids)

    def plan_part(self, terms, budget):
        """One connected part: MAX OUT its free variables, or PIN the best switch
        and plan each of its values -- whichever costs fewer lookups."""
        if budget <= 0:
            return None
        steps, core, leftover, cost = self.eliminate(terms)           # option MAX
        limit = min(budget, cost)
        v = self.switch(terms)                                        # option PIN
        if v is not None:
            branches = [[self.fix(t, v, a) for t in terms] for a in range(self.dom[v])]
            kids, spent = self.plan_all(branches, self.plan, limit, spent=self.dom[v])
            if kids is not None and spent < limit:
                return self.pin_node(v, kids)
        if cost > budget:
            return None
        return self.node("max", [frozenset(map(id, terms))], cost, cost, bool(core or steps),
                         terms=terms, steps=steps, core=core, leftover=leftover)

    def plan_all(self, problems, planner, budget, spent=0):
        """Plan sub-problems in turn; (None, spent) once they exceed the budget."""
        kids = []
        for p in problems:
            kid = planner(p, budget - spent)
            if kid is None:
                return None, spent
            kids.append(kid)
            spent += kid.cost
        return kids, spent

    def split(self, terms):
        """Group the terms into parts that share no variable."""
        parts = []                                            # [(variables, terms)]
        for t in terms:
            touching = ([p for p in parts if p[0] & set(t.scope)] if t.scope
                        else [p for p in parts if not p[0]])
            for p in touching:
                parts.remove(p)
            parts.append((set(t.scope).union(*(p[0] for p in touching)),
                          [x for p in touching for x in p[1]] + [t]))
        return [p[1] for p in parts]

    def switch(self, terms):
        """The variable whose value makes *other* variables vanish from its terms
        (fixing t in lam[t, y(t)] drops one y), scored by table entries saved per
        value; None if no variable saves any."""
        best, best_gain = None, 0
        for v in sorted({i for t in terms for i in t.scope}):
            gain = sum(self.size(i for i in t.scope if i != v) - self.size(self.fix(t, v, a).scope)
                       for t in terms if v in t.scope and len(t.scope) > 1
                       for a in range(self.dom[v])) / self.dom[v]
            if gain > best_gain:
                best, best_gain = v, gain
        return best

    def eliminate(self, terms):
        """Greedy variable elimination: maximise out the variable whose terms form
        the smallest table, until the variables left are all coupled -- the core,
        pinned with one reduced constraint per value.
        Returns (steps, core, leftover tables, cost), a step being (var, inputs, joint)."""
        tables = [(t.scope, t) for t in terms]           # (scope, Term or step number)
        free = {i for t in terms for i in t.scope}
        steps, cost = [], 0
        while free:
            options = []
            for v in sorted(free):
                inputs = [tb for tb in tables if v in tb[0]]
                joint = tuple(sorted(set().union(*(tb[0] for tb in inputs))))
                options.append((self.size(joint), len(inputs), v, inputs, joint))
            size, n, v, inputs, joint = min(options, key=lambda o: o[:3])
            if len(joint) == len(free):                  # all coupled: the rest is
                alone = [o for o in options if o[1] == 1 and len(o[4]) > 1]
                if not alone:                            # the core, except variables
                    break                                # that sit in one term only
                size, n, v, inputs, joint = min(alone, key=lambda o: o[:3])
            cost += size * n
            tables = ([tb for tb in tables if v not in tb[0]]
                      + [(tuple(i for i in joint if i != v), len(steps))])
            steps.append((v, inputs, joint))
            free.discard(v)
        core = tuple(sorted(free))
        return steps, core, tables, cost + self.size(core) * max(1, len(tables))

    def pin_node(self, v, kids):
        return self.node("pin", [v, *map(id, kids)], sum(k.cost for k in kids) + self.dom[v],
                         self.dom[v], True, var=v, kids=kids)

    def node(self, kind, key, cost, own, has_vars, **fields):
        """Identical sub-problems share one node, planned and evaluated once.
        cost: lookups of the whole subtree; own: of this node alone."""
        key = (kind, *key)
        if key not in self._nodes:
            self._nodes[key] = Node(kind=kind, cost=cost, own=own, has_vars=has_vars, **fields)
        return self._nodes[key]

    def walk(self, nd, seen=None):
        """Every node of the plan, once."""
        seen = {} if seen is None else seen
        if id(nd) not in seen:
            seen[id(nd)] = nd
            for kid in getattr(nd, "kids", []):
                self.walk(kid, seen)
        return list(seen.values())

    # -- 3. evaluate the plan at a dual point (numpy only) --------------------

    def rows(self, x):
        """For each reduced constraint, the stratum maximising lam[idx].sum() - rhs
        at x = [lam..., lam_norm]."""
        x = np.asarray(x, float)
        r = self.evaluate(self.root, x[:-1], {}, True)
        return r._replace(h=r.h + x[-1])

    def active(self, x, tol=1e-9):
        """The binding (or violated) reduced constraints at x, worst first."""
        r = self.rows(x)
        return [{"violation": float(r.h[k]), "idx": r.idx[k], "rhs": float(r.rhs[k]),
                 "stratum": {self.names[i]: int(a) for i, a in enumerate(r.stratum[k]) if a >= 0}}
                for k in np.argsort(-r.h) if r.h[k] >= -tol]

    def evaluate(self, nd, lam, memo, every):
        """Rows of a node: one per reduced constraint (every=True) or just the best.
        memo makes shared nodes run once per call."""
        if (id(nd), every) not in memo:
            if nd.kind == "max":
                r = self.evaluate_max(nd, lam, every)
            elif nd.kind == "pin":                          # one block per value
                blocks = []
                for a, kid in enumerate(nd.kids):
                    b = self.evaluate(kid, lam, memo, every)
                    stratum, pinned = b.stratum.copy(), b.pinned.copy()
                    stratum[:, nd.var], pinned[:, nd.var] = a, every
                    blocks.append(b._replace(stratum=stratum, pinned=pinned))
                r = Rows(*map(np.concatenate, zip(*blocks)))
                r = r if every else r.best()
            else:                                           # add independent parts; only
                fan = [k for k in nd.kids if k.has_vars]    # a lone one keeps all rows
                parts = [self.evaluate(k, lam, memo, every and fan == [k]) for k in nd.kids]
                r = parts[0]
                for p in parts[1:]:
                    r = r + p
            memo[id(nd), every] = r
        return memo[id(nd), every]

    def evaluate_max(self, nd, lam, every):
        """Maximise the free variables out (remembering argmaxes), then read off the
        maximising stratum for each core value."""
        dom, reduced, argmax = self.dom, {}, []

        def table(scope, src, axes):            # a Term or an earlier step, on axes
            a = (reduced[src] if isinstance(src, int)
                 else lam[src.table] if src.kind == "lam" else -src.table)
            return np.reshape(a, [dom[i] if i in scope else 1 for i in axes])

        for k, (v, inputs, joint) in enumerate(nd.steps):
            T = np.broadcast_to(sum(table(s, src, joint) for s, src in inputs),
                                [dom[i] for i in joint])
            argmax.append(T.argmax(axis=joint.index(v)))
            reduced[k] = T.max(axis=joint.index(v))
        shape = [dom[i] for i in nd.core]
        C = np.broadcast_to(np.asarray(sum(table(s, src, nd.core) for s, src in nd.leftover),
                                       float), shape)

        picks = np.arange(C.size) if every else np.array([C.argmax()])
        S = np.full((len(picks), len(dom)), -1, np.int64)
        for i, col in zip(nd.core, np.unravel_index(picks, shape)):
            S[:, i] = col
        for (v, _, joint), arg in zip(reversed(nd.steps), reversed(argmax)):
            S[:, v] = arg[tuple(S[:, i] for i in joint if i != v)]
        pinned = np.zeros(S.shape, bool)
        pinned[:, list(nd.core)] = every
        return Rows(C.reshape(-1)[picks], *self.assemble(nd.terms, S), S, pinned)

    def assemble(self, terms, S):
        """The dual row of each stratum in S: lam indices and rhs."""
        idx, rhs = np.full((len(S), self.nnz), -1, np.int64), np.zeros(len(S))
        for t in terms:
            value = self.tabulate(t)[tuple(S[:, i] for i in t.scope)]
            if t.kind == "lam":
                idx[:, t.slot] = value
            else:
                rhs += value
        return idx, rhs

    # -- 4. check against brute force, and print --------------------------------

    def enumerate(self):
        """Brute force: every stratum and its row (strata, lam indices, rhs)."""
        S = np.stack(np.unravel_index(np.arange(self.n_strata), self.dom), axis=1)
        return (S, *self.assemble(self.terms, S))

    def check(self, trials=5, seed=0, tol=1e-9):
        """At random lam: every returned row is a real stratum row, its value is the
        max over the strata sharing its pinned values, and the pinned values
        partition the strata -- so the reduced constraints equal the full set."""
        S, idx, rhs = self.enumerate()
        rng, err = np.random.default_rng(seed), 0.0
        for _ in range(trials):
            x = rng.standard_normal(int(idx.max()) + 2)
            brute, r = x[idx].sum(axis=1) + x[-1] - rhs, self.rows(x)
            covered = np.zeros(len(S), int)
            for h, row_idx, row_rhs, s, pin in zip(*r):
                same = (S[:, pin] == s[pin]).all(axis=1)       # strata of this constraint
                covered += same
                k = np.ravel_multi_index(np.maximum(s, 0), self.dom)
                assert same[k] and (idx[k] == row_idx).all() and abs(rhs[k] - row_rhs) < tol, \
                    "returned row is not a stratum row"
                err = max(err, abs(brute[same].max() - h))
            assert (covered == 1).all(), "pinned values do not partition the strata"
        assert err < tol, f"differs from brute force by {err:.1e}"
        return {"strata": len(S), "reduced_constraints": len(r.h), "max_error": float(err)}

    def describe(self, max_lines=60):
        """The plan as an indented tree; '(as above)' marks a shared node."""
        nm, label, lines, shown = self.names, {id(n): k for k, n in enumerate(self.nodes)}, [], set()

        def show(nd, pad, head=""):
            tag = f"{pad}{head}#{label[id(nd)]}"
            if id(nd) in shown:
                return lines.append(tag + " (as above)")
            shown.add(id(nd))
            if nd.kind == "pin":
                lines.append(f"{tag} PIN {nm[nd.var]}:")
                values = {}
                for a, kid in enumerate(nd.kids):
                    values.setdefault(id(kid), (kid, []))[1].append(str(a))
                for kid, vals in values.values():
                    show(kid, pad + "    ", f"{nm[nd.var]}={','.join(vals)}: ")
            elif nd.kind == "sum":
                lines.append(f"{tag} SPLIT into {len(nd.kids)} independent parts:")
                for kid in nd.kids:
                    show(kid, pad + "    ")
            else:
                over = f" over ({', '.join(nm[i] for i in nd.core)})" if nd.core else ""
                out = ", ".join(nm[v] for v, _, _ in nd.steps)
                lines.append(f"{tag} MAX{over}" + (f", maximising out {out} inside," if out else "")
                             + " of")
                lines.extend(f"{pad}      {t}" for t in nd.terms)

        show(self.root, "")
        if max_lines and len(lines) > max_lines:
            lines[max_lines:] = [f"... ({len(lines) - max_lines} more lines)"]
        return (f"{len(nm)} latent variables, {self.n_strata} strata, {self.nnz} lam + "
                f"{len(self.spec.rhs_terms)} rhs terms\nreduced constraints: {self.n_reduced}"
                f"   lookups per max search: {self.lookups} (brute force: "
                f"{self.n_strata * self.nnz})   z3 queries: {self.z3_queries}\n\n"
                + "\n".join(lines) + "\n  + lam_norm <= 0")


# ============================================================================
# front end: any DAG, any counterfactual query
# ============================================================================

class CF:
    """A counterfactual value var_{do}, usable as an intervention value."""

    def __init__(self, var, do=None):
        self.var, self.do = var, dict(do or {})


class Query:
    """A sum of coef * E[var | do] and coef * P(var = value | do)."""

    def __init__(self, terms):
        self.terms = list(terms)                     # (coef, kind, var, value, do)

    def __add__(self, other):
        return Query(self.terms + other.terms)

    def __mul__(self, c):
        return Query([(c * t[0], *t[1:]) for t in self.terms])

    __rmul__ = __mul__

    def __sub__(self, other):
        return self + other * -1.0


class CausalModel:
    """
    A discrete DAG, e.g. CausalModel("Z->X, X->Y, X<->Y", {"Z": 3, "X": 2, "Y": 3}).
    Exogenous variables (default: roots without <->) are independent of the
    latent; the others share one latent and get a response function each.
    regimes: () observational, ("M",) an experiment on M.  Queries: m.E, m.P
    with + - *; a do value may be m.cf(var, do) for nested counterfactuals.
    """

    def __init__(self, edges, card, exogenous=None, values=None, regimes=((),), p_exog=None):
        directed, confounded = [], set()
        for e in (edges.split(",") if isinstance(edges, str) else edges):
            if "<->" in e:
                confounded |= {s.strip() for s in e.split("<->")}
            elif e.strip():
                chain = [s.strip() for s in e.split("->")]
                directed += zip(chain[:-1], chain[1:])
        self.card = {v: int(n) for v, n in card.items()}
        self.parents = {v: [a for a, b in directed if b == v] for v in self.card}
        self.exo = [v for v in self.card if (v in exogenous if exogenous is not None
                                             else not self.parents[v] and v not in confounded)]
        self.endo = [v for v in self.card if v not in self.exo]
        self.values = {v: np.arange(n, dtype=float) for v, n in self.card.items()}
        self.values.update({v: np.asarray(a, float) for v, a in (values or {}).items()})
        shape = [self.card[v] for v in self.exo]
        self.p_exog = (np.full(shape, 1.0 / prod(shape)) if p_exog is None
                       else np.asarray(p_exog, float).reshape(shape))
        self.regimes = [tuple(r) for r in regimes]

    def E(self, var, do=None):
        return Query([(1.0, "E", var, None, dict(do or {}))])

    def P(self, var, value, do=None):
        return Query([(1.0, "P", var, int(value), dict(do or {}))])

    def cf(self, var, do=None):
        return CF(var, do)

    def parse_query(self, text):
        """ "E[Y|do(X=1)] - E[Y|do(X=0)]",  "P(Y=1|do(X=0,W=2))", ... """
        pat = (r"([+-]?)\s*([\d.]+)?\s*\*?\s*(E|P)\s*[\[(]\s*(\w+)\s*"
               r"(?:=\s*(\d+))?\s*(?:\|\s*do\s*\(([^)]*)\))?\s*[\])]")
        if re.sub(pat, "", text).strip() or not re.search(pat, text):
            raise ValueError(f"cannot read query {text!r}")
        return Query([((-1.0 if sign == "-" else 1.0) * float(coef or 1), kind, var,
                       int(value) if value else None,
                       {k.strip(): int(v) for k, v in (p.split("=") for p in do.split(",")
                                                        if p.strip())})
                      for sign, coef, kind, var, value, do in re.findall(pat, text)])

    def value(self, var, exo, do, sp, R):
        """var in the world (exo, do), as a z3 expression or an int."""
        if var in do:
            d = do[var]
            return self.value(d.var, exo, d.do, sp, R) if isinstance(d, CF) else d
        if var in exo:
            return exo[var]
        pa = self.parents[var]
        return sp.pick(R[var], flat_index([self.value(p, exo, do, sp, R) for p in pa],
                                          [self.card[p] for p in pa]))

    def spec(self, query, sign=+1):
        """The rows  sum lam[...] + lam_norm <= sign * query."""
        sp, card = StratumSpec(), self.card
        grid = lambda vs: itertools.product(*(range(card[v]) for v in vs))    # noqa: E731
        R = {v: [sp.var(f"{v}[{','.join(f'{p}={c}' for p, c in zip(self.parents[v], cfg))}]",
                        card[v]) for cfg in grid(self.parents[v])]
             for v in self.endo}                                  # response functions
        val = {v: sp.table(f"val_{v}", self.values[v]) for v in card}

        offset = 0                                                # one lam per data block
        for regime in self.regimes:
            given, measured = self.exo + list(regime), [v for v in self.endo if v not in regime]
            for cfg in grid(given):
                world = dict(zip(given, cfg))
                exo, do = {v: world[v] for v in self.exo}, {v: world[v] for v in regime}
                cell = flat_index([self.value(v, exo, do, sp, R) for v in measured],
                                  [card[v] for v in measured])
                sp.lam(cell + offset if offset else cell)
                offset += prod(card[v] for v in measured)
        self.n_obs = offset

        weights = {}                                              # the query, as rhs terms
        for coef, kind, var, target, do in query.terms:
            free = [v for v in self.exo if v not in do]           # averaged with p_exog
            w = self.p_exog.sum(axis=tuple(i for i, v in enumerate(self.exo) if v in do))
            for cfg in grid(free):
                y = self.value(var, dict(zip(free, cfg)), do, sp, R)
                y = y if z3.is_expr(y) else z3.IntVal(int(y))
                e = val[var](y) if kind == "E" else z3.If(y == target, z3.RealVal(1), z3.RealVal(0))
                weights[e.get_id()] = (weights.get(e.get_id(), (0.0,))[0]
                                       + coef * float(np.asarray(w)[cfg]), e)
        for w, e in weights.values():
            if w:
                sp.rhs(e, sign * w)
        return sp

    def decompose(self, query, sign=+1, pin=()):
        return Decomposition(self.spec(query, sign), pin=pin)


# ============================================================================
# command line
# ============================================================================

EXAMPLES = {                                   # dag, cardinalities, data, query
    "iv": ("Z->X, X->Y, X<->Y", {"Z": 3, "X": 2, "Y": 3}, [()],
           lambda m: m.E("Y", do={"X": 1}) - m.E("Y", do={"X": 0})),
    "med": ("D->M, M->Y, D->Y, M<->Y", {"D": 2, "M": 2, "Y": 3}, [(), ("M",)],
            lambda m: m.E("Y", do={"D": 0, "M": m.cf("M", do={"D": 1})})
            - m.E("Y", do={"D": 0, "M": m.cf("M", do={"D": 0})})),
    "ev": ("X->D, X->Y, D->Y, D<->Y", {"X": 3, "D": 2, "Y": 3}, [()],
           lambda m: m.E("Y", do={"D": 1}) - m.E("Y", do={"D": 0})),
}


def main():
    p = argparse.ArgumentParser(description="Find the max reduction of a dual with z3.")
    p.add_argument("--example", choices=EXAMPLES,
                   help="iv: instrument, ATE; med: mediation, NIE; ev: education/voting, ATE")
    p.add_argument("--dag", help='e.g. "Z->X, X->Y, X<->Y"')
    p.add_argument("--card", nargs="*", default=[], help="e.g. Z=3 X=2 Y=3 (overrides --example)")
    p.add_argument("--query", help='e.g. "E[Y|do(X=1)] - E[Y|do(X=0)]" or "P(Y=1|do(X=1))"')
    p.add_argument("--regimes", nargs="*", help='data: "" observational, "M" experiment on M')
    p.add_argument("--pin", nargs="*", default=[], help="variables to pin first")
    p.add_argument("--lines", type=int, default=60, help="0 prints the whole plan")
    p.add_argument("--max-check", type=int, default=2_000_000,
                   help="skip the brute-force check above this many strata")
    args = p.parse_args()

    if args.example:
        dag, card, regimes, query = EXAMPLES[args.example]
    elif args.dag and args.card and args.query:
        dag, card, regimes, query = args.dag, {}, [()], None
    else:
        p.error("give --example, or --dag with --card and --query")
    card = {**card, **{k: int(v) for k, v in (c.split("=") for c in args.card)}}
    if args.regimes is not None:
        regimes = [tuple(r.replace(",", " ").split()) for r in args.regimes]

    m = CausalModel(dag, card, regimes=regimes)
    dec = m.decompose(query(m) if query else m.parse_query(args.query), pin=args.pin)
    print(dec.describe(args.lines))
    if dec.n_strata <= args.max_check:
        print("\ncheck against brute force:", dec.check())
    else:
        print(f"\n{dec.n_strata} strata: brute-force check skipped")


if __name__ == "__main__":
    main()
