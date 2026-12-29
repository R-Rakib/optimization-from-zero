# Chapter 26: Risk, Disruption and Resilience
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import numpy as np
import matplotlib.pyplot as plt

def chain(
    stock_days=5,
    backup=0.0,
    backup_delay=10,
    down=(20, 50),
    days=100,
    ramp=10,
):
    """Supplier -> factory -> shop. Demand 1 per day. The supplier fails between down[0] and down[1]."""
    raw, goods, serve = float(stock_days), 3.0, []
    for t in range(days):
        sup = (
            0.0
            if down[0] <= t < down[1]
            else min(1.3, 1 + 0.3 * (raw < stock_days))
            * (min(1, (t - down[1] + 1) / ramp) if t >= down[1] else 1)
        )
        if down[0] + backup_delay <= t < down[1] + ramp:
            sup += backup
        raw = min(raw + sup, max(stock_days, 1))
        make = min(raw, 1 + 0.2 * (goods < 3))
        raw -= make
        goods += make
        s = min(goods, 1)
        goods -= s
        serve.append(s)
    return np.array(serve)

for name, kw in {
    "5 days of stock": {},
    "20 days of stock": {"stock_days": 20},
    "5 days + backup supplier (60%)": {"backup": 0.6},
}.items():
    s = chain(**kw)
    plt.plot(100 * s, lw=2, label=name)
    print(
        f"{name:32} lost service {np.sum(1 - s):5.1f} days, lowest {s.min():4.0%}, below 95% for {int((s < .95).sum())} days"
    )
plt.xlabel("Day")
plt.ylabel("Service (%)")
plt.legend(fontsize=8)
plt.show()

import highspy
import pandas as pd

parts = {"steel": 4, "chip": 1, "seat": 1, "screw": 200}
price = {"steel": 90, "chip": 35, "seat": 260, "screw": 0.02}
pipeline = {"steel": 900, "chip": 150, "seat": 80, "screw": 14000}
ttr = {"steel": 2, "chip": 12, "seat": 3, "screw": 6}
sources = {
    "steel": [("A", 260), ("B", 300)],
    "chip": [("C", 105)],
    "seat": [("D", 70), ("E", 60)],
    "screw": [("F", 22000)],
}
DEMAND, MARGIN = 100, 4000  # per week

def impact(node, weeks):
    """Lost profit if this supplier is gone for some weeks: an LP over time that reacts as well as possible."""
    h = highspy.Highs()
    h.silent()
    T = range(weeks)
    car = h.addVariables(weeks, lb=0, ub=DEMAND)
    for p, k in parts.items():
        s = h.addVariables(weeks, lb=0)
        capac = sum(c for n, c in sources[p] if n != node)
        for t in T:
            h.addConstr(
                (s[t - 1] if t else float(pipeline[p]))
                + float(capac)
                - k * car[t]
                >= 1 * s[t]
            )
    h.maximize(h.qsum(car[t] for t in T))
    return MARGIN * (DEMAND * weeks - h.getObjectiveValue())

rows = []
for p, src in sources.items():
    for n, _ in src:
        tts = next((w - 1 for w in range(1, 60) if impact(n, w) > 1), 60)
        rows.append(
            (
                n,
                p,
                round(parts[p] * price[p] * DEMAND),
                ttr[p],
                tts,
                impact(n, ttr[p]) / 1000,
            )
        )
print(
    pd.DataFrame(
        rows,
        columns=[
            "supplier",
            "part",
            "money per week",
            "TTR",
            "TTS",
            "loss (thousand)",
        ],
    )
    .sort_values("loss (thousand)", ascending=False)
    .to_string(index=False)
)

g = np.random.default_rng(8)
n, m = 24, 11
A, B = g.uniform(0, 100, (n, 2)), g.uniform(0, 100, (m, 2))
c = np.linalg.norm(A[:, None] - B[None], axis=2)
d = g.integers(5, 25, n).astype(float)
cap = g.integers(55, 95, m).astype(float)
f = g.uniform(1500, 2800, m).round()
wall = (0.35 * f).round()
fail = np.where(B[:, 0] < 45, 0.10, 0.03)  # the west is in a flood zone
west = [j for j in range(m) if B[j, 0] < 45]
events = (
    [(1 - fail.sum() - 0.05, [])]
    + [(float(p), [j]) for j, p in enumerate(fail)]
    + [(0.03, west), (0.02, [j for j in range(m) if j not in west])]
)  # nothing, one site, a flood in the west, a storm in the east

def design(weight, budget_pen=150.0):
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", 20.0)
    q = h.qsum
    y, w = h.addBinaries(m), h.addBinaries(m)
    oper, bad = [], []
    for j in range(m):
        h.addConstr(1 * w[j] <= y[j])
    for pr, dead in events:
        x, u = h.addVariables(n, m, lb=0), h.addVariables(n, lb=0)
        for i in range(n):
            h.addConstr(q(x[i, j] for j in range(m)) + u[i] == 1)
            [h.addConstr(1 * x[i, j] <= y[j]) for j in range(m)]
        for j in range(m):
            h.addConstr(
                q(d[i] * x[i, j] for i in range(n))
                <= cap[j] * (w[j] if j in dead else y[j])
            )
        oper.append(
            q(d[i] * c[i, j] * x[i, j] for i in range(n) for j in range(m))
        )
        bad.append(q(float(d[i]) * u[i] for i in range(n)))
    build = q(f[j] * y[j] + wall[j] * w[j] for j in range(m))
    short = q(e[0] * b for e, b in zip(events, bad))
    h.addConstr(1 * bad[0] == 0)
    h.minimize(
        build
        + oper[0]
        + weight * short
        + q(1e-3 * o + b for o, b in zip(oper[1:], bad[1:]))
    )
    return (
        h.val(build) + h.val(oper[0]),
        h.val(short) / d.sum(),
        h.val(bad[-2]) / d.sum(),
        [j for j in range(m) if h.val(y[j]) > 0.5],
        [j for j in range(m) if h.val(w[j]) > 0.5],
    )

res = [design(w) for w in (0, 25, 50, 75, 100, 150, 250, 1000)]
plt.plot(
    [r[0] / res[0][0] * 100 - 100 for r in res],
    [100 * r[1] for r in res],
    "o-",
)
plt.xlabel("Extra cost on normal days (%)")
plt.ylabel("Expected unserved demand (%)")
plt.show()
print("extra cost  expected loss  loss in the great flood  open -> fortified")
for r in res:
    print(
        f"{r[0] / res[0][0] - 1:9.1%} {r[1]:13.2%} {r[2]:17.0%}         {r[3]} -> {r[4]}"
    )

import networkx as nx
from scipy.stats import spearmanr

def random_chain(seed, tiers=(12, 9, 7, 10)):
    r = np.random.default_rng(seed)
    G = nx.DiGraph()
    names = [[(t, i) for i in range(k)] for t, k in enumerate(tiers)]
    dem = r.integers(10, 30, tiers[-1])
    for t in range(3):
        for v in names[t + 1]:
            [
                G.add_edge(names[t][k], v)
                for k in r.choice(tiers[t], r.integers(1, 4), replace=False)
            ]
    for layer in names[:-1]:
        s = r.dirichlet(np.ones(len(layer)) * 2) * dem.sum() * 1.5
        [G.add_node(v, cap=float(k)) for v, k in zip(layer, s)]
    for v, k in zip(names[-1], dem):
        G.add_node(v, cap=float(k))
    return G, names

def served(G, names, dead=None):
    H = nx.DiGraph()
    for v, a in G.nodes(data=True):
        if v != dead:
            H.add_edge((v, "in"), (v, "out"), capacity=a.get("cap", 0.0))
    for a, b in G.edges:
        if dead not in (a, b):
            H.add_edge((a, "out"), (b, "in"), capacity=1e6)
    for v in names[0]:
        if v != dead:
            H.add_edge("S", (v, "in"), capacity=1e6)
    for v in names[-1]:
        H.add_edge((v, "out"), "T", capacity=1e6)
    return nx.maximum_flow_value(H, "S", "T")

cor = {"betweenness": [], "number of links": [], "own capacity": []}
hit = []
for s in range(25):
    G, N = random_chain(s)
    full = served(G, N)
    mid = [v for l in N[:-1] for v in l]
    loss = np.array([full - served(G, N, v) for v in mid])
    bt = nx.betweenness_centrality(G)
    M = {
        "betweenness": [bt[v] for v in mid],
        "number of links": [G.degree(v) for v in mid],
        "own capacity": [G.nodes[v]["cap"] for v in mid],
    }
    for k, x in M.items():
        cor[k].append(spearmanr(x, loss)[0])
    hit.append(np.argmax(M["betweenness"]) == loss.argmax())
for k, v in cor.items():
    print(
        f"rank correlation with the real damage:  {k:16} {np.nanmean(v):.2f}"
    )
print(
    f"the node with the highest betweenness is really the most critical one in {np.mean(hit):.0%} of the networks"
)

need = next(
    s
    for s in range(100, 5000, 10)
    if (pipeline.update(chip=s) or impact("C", 12)) < 1
)
print(
    "chips needed on stock:",
    need,
    "= value",
    need * price["chip"],
    " against a loss of",
    end=" ",
)
pipeline.update(chip=150)
print(int(impact("C", 12)))
