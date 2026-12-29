# Chapter 25: Closed-Loop, Green and Circular Supply Chains
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class Loop:
    def __init__(self, seed=3, S=3, P=4, C=22, G=7):
        g = np.random.default_rng(seed)
        self.n = S, P, C, G
        self.xy = [g.uniform(0, 200, (m, 2)) for m in self.n]
        ds = lambda a, b: np.linalg.norm(
            self.xy[a][:, None] - self.xy[b][None], axis=2
        )
        self.sp, self.pc, self.cg, self.gp = (
            ds(0, 1),
            ds(1, 2),
            ds(2, 3),
            ds(3, 1),
        )
        self.d = g.integers(40, 160, C).astype(float)
        self.capP = g.integers(700, 1300, P).astype(float)
        self.capG = g.integers(150, 350, G).astype(float)
        self.fP = g.integers(9000, 16000, P).astype(float)
        self.fG = g.integers(900, 2000, G).astype(float)
        (
            self.new,
            self.make,
            self.freight,
            self.sortc,
            self.refurb,
            self.recyc,
            self.dump,
            self.second,
        ) = (
            24.5,
            15.0,
            0.05,
            3.0,
            8.0,
            5.0,
            4.0,
            19.0,
        )  # money per unit
        (
            self.e_new,
            self.e_make,
            self.e_km,
            self.e_rec,
            self.e_ref,
            self.e_dump,
            self.credit,
        ) = (
            9.0,
            4.0,
            0.012,
            2.5,
            1.0,
            1.5,
            3.0,
        )  # kg CO2 per unit; credit: a resold item replaces part of a new one
        self.rho, self.alpha, self.beta, self.eta, self.low = (
            0.45,
            0.3,
            0.5,
            0.85,
            0.0,
        )
        self.jobP, self.jobG = 60, 14

def clsc(D, tax=0.0, cap=None, trade=None, seconds=30.0, extra=None):
    """tax: price per kg CO2;  cap: limit on emissions;  trade: price of certificates when the cap can be traded."""
    S, P, C, G = map(range, D.n)
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", seconds)
    q = h.qsum
    y, z = h.addBinaries(len(P)), h.addBinaries(len(G))
    R, X, B, M = (
        h.addVariables(a, b, lb=0)
        for a, b in (
            (D.n[0], D.n[1]),
            (D.n[1], D.n[2]),
            (D.n[2], D.n[3]),
            (D.n[3], D.n[1]),
        )
    )
    res, was = h.addVariables(D.n[3], lb=0), h.addVariables(D.n[3], lb=0)
    for c in C:
        h.addConstr(q(X[p, c] for p in P) == D.d[c])
        h.addConstr(q(B[c, g] for g in G) <= D.rho * D.d[c])
        h.addConstr(q(B[c, g] for g in G) >= D.low * D.d[c])
    for p in P:
        h.addConstr(
            q(R[s, p] for s in S) + D.eta * q(M[g, p] for g in G)
            == q(X[p, c] for c in C)
        )
        h.addConstr(q(X[p, c] for c in C) <= D.capP[p] * y[p])
    for g in G:
        got = lambda: q(B[c, g] for c in C)
        h.addConstr(got() <= D.capG[g] * z[g])
        h.addConstr(res[g] + q(M[g, p] for p in P) + was[g] == got())
        h.addConstr(1 * res[g] <= D.alpha * got())
        h.addConstr(
            res[g] + q(M[g, p] for p in P) <= (D.alpha + D.beta) * got()
        )
    lanes = ((R, D.sp), (X, D.pc), (B, D.cg), (M, D.gp))
    km = lambda f: (
        q(f * m[k] * v for A, m in lanes for k, v in np.ndenumerate(A))
        if not isinstance(R, dict)
        else q(f * float(m[k]) * v for A, m in lanes for k, v in A.items())
    )
    allv = lambda A: q(A.values()) if isinstance(A, dict) else q(A.ravel())
    cost = (
        q(D.fP[p] * y[p] for p in P)
        + q(D.fG[g] * z[g] for g in G)
        + D.new * allv(R)
        + D.make * allv(X)
        + km(D.freight)
        + D.sortc * allv(B)
        + D.recyc * allv(M)
        + (D.refurb - D.second) * allv(res)
        + D.dump * allv(was)
    )
    co2 = (
        D.e_new * allv(R)
        + D.e_make * allv(X)
        + km(D.e_km)
        + D.e_rec * allv(M)
        + (D.e_ref - D.credit) * allv(res)
        + D.e_dump * allv(was)
    )
    jobs = q(D.jobP * y[p] for p in P) + q(D.jobG * z[g] for g in G)
    obj = cost + tax * co2
    if cap is not None and trade is None:
        h.addConstr(co2 <= float(cap))
    if trade is not None:
        buy, sell = h.addVariable(lb=0), h.addVariable(lb=0)
        h.addConstr(co2 + sell - buy == float(cap))
        obj = obj + 1.02 * trade * buy - 0.98 * trade * sell
    if extra:
        obj = extra(h, obj, cost, co2, jobs)
    h.minimize(obj)
    st = h.modelStatusToString(h.getModelStatus())
    if "nfeasible" in st:
        return None
    v = lambda e: float(h.val(e))
    return {
        "cost": v(cost),
        "pays": v(obj),
        "co2": v(co2),
        "collected": v(allv(B)) / D.d.sum(),
        "recycled": v(allv(M)),
        "resold": v(allv(res)),
        "new": v(allv(R)),
        "centres": int(sum(v(1 * z[g]) > 0.5 for g in G)),
        "jobs": v(jobs),
    }

D = Loop()
a = clsc(D)
D0 = Loop()
D0.rho = 0.0
b = clsc(D0)
print(
    pd.DataFrame({"no return flow": b, "closed loop": a})
    .round(2)
    .drop("pays")
    .to_string()
)

rows = [(t, clsc(D, tax=t)) for t in (0, 0.2, 1, 2, 5, 8, 12, 20, 40)]
print(
    pd.DataFrame(
        [
            {
                "tax": t,
                **{
                    k: r[k]
                    for k in ("cost", "co2", "collected", "centres", "new")
                },
            }
            for t, r in rows
        ]
    )
    .round(2)
    .to_string(index=False)
)
fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.8))
ax[0].plot([t for t, _ in rows], [r["co2"] for _, r in rows], "o-")
ax[0].set_xlabel("Tax per kg")
ax[0].set_ylabel("Emissions (kg)")
lo = rows[-1][1]["co2"]
caps = np.linspace(a["co2"], lo, 7)
cc = [clsc(D, cap=c + 1) for c in caps]
ax[1].plot([r["co2"] for r in cc], [r["cost"] for r in cc], "o-", color="C1")
ax[1].set_xlabel("Cap (kg)")
ax[1].set_ylabel("Cost")
plt.tight_layout()
plt.show()
E = 0.9 * a["co2"]
r = clsc(D, cap=E, trade=1.0)
print(
    f"cap and trade: cap {E:.0f}, own emissions {r['co2']:.0f} -> {'sells' if r['co2'] < E else 'buys'} {abs(E - r['co2']):.0f} certificates"
)

def eps(limit, jobs):
    def f(h, obj, cost, co2, j):
        h.addConstr(co2 <= float(limit))
        h.addConstr(j >= jobs)
        return 1 * cost

    return f

base_j = a["jobs"]
hi, lo = a["co2"], rows[-1][1]["co2"]
tab = pd.DataFrame(
    index=[f"jobs >= {int(base_j + j)}" for j in (0, 40, 80)],
    columns=[f"CO2 -{k:.1%}" for k in (0, 0.025, 0.05)],
    dtype=float,
)
for i, j in enumerate((0, 40, 80)):
    for m, k in enumerate((0, 0.025, 0.05)):
        r = clsc(D, extra=eps(hi * (1 - k) + 1, base_j + j))
        tab.iloc[i, m] = np.nan if r is None else r["cost"] / a["cost"] - 1
print("extra cost against the cheapest plan:")
print((100 * tab).round(1).to_string())

def two_stage(D, scen, fix=None, seconds=30.0):
    """scen: list of (return rate, good share, medium share). Buildings first, flows per scenario."""
    S, P, C, G = map(range, D.n)
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", seconds)
    q = h.qsum
    y, z = h.addBinaries(len(P)), h.addBinaries(len(G))
    ops = []
    if fix:
        [
            h.addConstr(1 * v == float(f))
            for A, F in ((y, fix[0]), (z, fix[1]))
            for v, f in zip([A[i] for i in range(len(F))], F)
        ]
    for rho, al, be in scen:
        X = {(p, c): h.addVariable(lb=0) for p in P for c in C}
        B = {(c, g): h.addVariable(lb=0) for c in C for g in G}
        M = {(g, p): h.addVariable(lb=0) for g in G for p in P}
        R = {p: h.addVariable(lb=0) for p in P}
        res, was = {g: h.addVariable(lb=0) for g in G}, {
            g: h.addVariable(lb=0) for g in G
        }
        un = {c: h.addVariable(lb=0) for c in C}
        for c in C:
            h.addConstr(q(X[p, c] for p in P) == D.d[c])
            h.addConstr(
                q(B[c, g] for g in G) + un[c] == float(rho * D.d[c])
            )  # a law: every returned item must be handled
        for p in P:
            h.addConstr(
                R[p] + D.eta * q(M[g, p] for g in G) == q(X[p, c] for c in C)
            )
            h.addConstr(q(X[p, c] for c in C) <= D.capP[p] * y[p])
        for g in G:
            h.addConstr(q(B[c, g] for c in C) <= D.capG[g] * z[g])
            h.addConstr(
                res[g] + q(M[g, p] for p in P) + was[g]
                == q(B[c, g] for c in C)
            )
            h.addConstr(res[g] <= al * q(B[c, g] for c in C))
            h.addConstr(
                res[g] + q(M[g, p] for p in P)
                <= (al + be) * q(B[c, g] for c in C)
            )
        ops.append(
            q((D.new + D.freight * D.sp[:, p].min()) * R[p] for p in P)
            + q((D.make + D.freight * D.pc[k]) * v for k, v in X.items())
            + q((D.sortc + D.freight * D.cg[k]) * v for k, v in B.items())
            + q((D.recyc + D.freight * D.gp[k]) * v for k, v in M.items())
            + (D.refurb - D.second) * q(res.values())
            + D.dump * q(was.values())
            + 45 * q(un.values())
        )  # 45: emergency contractor
    h.minimize(
        q(D.fP[p] * y[p] for p in P)
        + q(D.fG[g] * z[g] for g in G)
        + 1 / len(scen) * q(ops)
    )
    return h.getObjectiveValue(), (
        [round(h.val(y[p])) for p in P],
        [round(h.val(z[g])) for g in G],
    )

def draw(n, seed):
    r = np.random.default_rng(seed)
    rho = np.clip(r.normal(0.4, 0.16, n), 0.05, 0.85)
    al = np.clip(
        0.45 - 0.5 * (rho - 0.4) + r.normal(0, 0.08, n) - 0.15, 0.02, 0.6
    )
    return [
        (float(a_), float(b_), 0.5) for a_, b_ in zip(rho, al)
    ]  # more returns, lower quality

test = draw(60, 7)
mean_ = [tuple(np.mean(test, 0))]
print(
    "correlation of rate and quality:",
    np.corrcoef(np.array(test)[:, :2].T)[0, 1].round(2),
)
for n_, sc in (
    ("plan for the average", mean_),
    ("6 scenarios", draw(6, 1)),
    ("20 scenarios", draw(20, 2)),
):
    _, f = two_stage(D, sc)
    print(
        f"{n_:22} centres {sum(f[1])}   cost on 60 new futures {two_stage(D, test, f)[0]:9.0f}"
    )

out = []
for name, ch in {
    "today": {},
    "law: collect 45%": {"low": 0.45},
    "new material -40%": {"new": 14.7},
    "yield 0.95": {"eta": 0.95},
}.items():
    E_ = Loop()
    [setattr(E_, k, v) for k, v in ch.items()]
    r = clsc(E_)
    out.append(
        {
            "case": name,
            "cost": r["cost"],
            "co2": r["co2"],
            "collected": r["collected"],
            "recycled": r["recycled"],
        }
    )
print(pd.DataFrame(out).round(2).to_string(index=False))
