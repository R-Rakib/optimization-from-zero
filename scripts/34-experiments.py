# Chapter 34: Computational Experiments That Convince
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import random
import numpy as np
import matplotlib.pyplot as plt

def ln(t, L):
    return sum(L[t[i - 1]][t[i]] for i in range(len(t)))

def two_opt(t, L):
    n, go = len(t), True
    while go:
        go = False
        for i in range(1, n - 1):
            a, b = t[i - 1], t[i]
            for j in range(i + 1, n):
                c, d = t[j], t[j + 1 - n]
                if L[a][c] + L[b][d] < L[a][b] + L[c][d] - 1e-9:
                    t[i : j + 1] = t[i : j + 1][::-1]
                    b = t[i]
                    go = True
    return t

def nn(L, s=0):
    t, left = [s], set(range(len(L))) - {s}
    while left:
        c = min(left, key=L[t[-1]].__getitem__)
        t.append(c)
        left.remove(c)
    return t

def once(L, seed):
    return ln(two_opt(nn(L), L), L)

def restarts(L, seed, k=12):
    r = random.Random(seed)
    return min(
        ln(two_opt(r.sample(range(len(L)), len(L)), L), L) for _ in range(k)
    )

def ils(L, seed, k=24, cuts=3, near=False):
    r = random.Random(seed)
    n = len(L)
    t = two_opt(nn(L), L)
    v = ln(t, L)
    for _ in range(k):
        p = r.randrange(n)
        q = t[p:] + t[:p]
        a, b, c = sorted(r.sample(range(1, 26 if near else n), 3))
        s = two_opt(q[:a] + q[b:c] + q[a:b] + q[c:], L)
        u = ln(s, L)
        if u < v:
            t, v = s, u
    return v

methods = {
    "2-opt once": once,
    "random restarts": restarts,
    "ILS": ils,
    "ILS, local kick": lambda L, s: ils(L, s, near=True),
}
INST, SEEDS = 30, 5
g = np.random.default_rng(0)
M = np.zeros((INST, len(methods), SEEDS))
sizes = np.resize([30, 45, 60], INST)
for i in range(INST):
    n = sizes[i]
    P = (
        g.uniform(0, 100, (n, 2))
        if i % 2
        else np.vstack(
            [
                g.normal(c, 9, (n // 3, 2))
                for c in ([20, 30], [75, 25], [50, 80])
            ]
        )
    )
    L = np.linalg.norm(P[:, None] - P[None], axis=2).tolist()
    for m, f in enumerate(methods.values()):
        M[i, m] = [f(L, s) for s in range(SEEDS)]
best = M.min((1, 2))
G = M / best[:, None, None] - 1
print("gap to the best known tour, 30 instances x 5 seeds")
print(f"{'':18}   mean   median    worst   solved best")
for m, k in enumerate(methods):
    x = G[:, m]
    print(
        f"{k:18} {x.mean():6.2%} {np.median(x):8.2%} {x.max():8.2%} {(x < 1e-9).mean():10.0%}"
    )

A = M.mean(2)
ratio = A / A.min(1, keepdims=True)
tau = np.linspace(1, 1.12, 300)
for m, k in enumerate(methods):
    plt.plot(
        tau, [(ratio[:, m] <= t + 1e-12).mean() for t in tau], lw=2, label=k
    )
plt.xlabel("Within this factor of the best method")
plt.ylabel("Share of instances")
plt.legend()
plt.show()

def sgm(t, shift=1.0):
    t = np.asarray(t, float)
    return np.exp(np.log(t + shift).mean()) - shift

old, new = [2, 3, 5, 8, 900], [1, 1.5, 2.5, 4, 1400]
print(
    "mean:           old %.0f s, new %.0f s  -> new looks slower"
    % (np.mean(old), np.mean(new))
)
print(
    "shifted geomean: old %.1f s, new %.1f s -> new is faster on most instances"
    % (sgm(old), sgm(new))
)

from scipy.stats import wilcoxon, friedmanchisquare

gap = G.mean(2)
print(
    "Friedman test over all methods: p = %.1e"
    % friedmanchisquare(*gap.T).pvalue
)
r = np.random.default_rng(0)
names = list(methods)
pv = []
for a, b in ((2, 0), (2, 1), (3, 2)):
    d = gap[:, a] - gap[:, b]
    boot = r.choice(d, (5000, len(d))).mean(1)
    p = wilcoxon(d[d != 0]).pvalue if (d != 0).any() else 1.0
    pv.append(
        (
            p,
            f"{names[a]} - {names[b]}",
            d.mean(),
            *np.quantile(boot, [0.025, 0.975]),
        )
    )
for k, (p, n, m, lo, hi) in enumerate(sorted(pv)):
    print(
        f"{n:32} mean difference {m:+.2%}  [{lo:+.2%}, {hi:+.2%}]   p = {p:.1e}   Holm limit {.05 / (len(pv) - k):.3f}"
    )

r = np.random.default_rng(3)
found = 0
for study in range(400):
    d = r.normal(0, 1, (20, 25))
    found += any(
        wilcoxon(x).pvalue < 0.05 for x in d
    )  # 20 useless variants of a method, 25 instances
print(
    f"20 useless ideas tested, at least one 'significant improvement' found in {found / 400:.0%} of the studies"
)

g = np.random.default_rng(9)
LL = []
for _ in range(16):
    P = g.uniform(0, 100, (50, 2))
    LL.append(np.linalg.norm(P[:, None] - P[None], axis=2).tolist())

def variant(kind, L, seed):
    r = random.Random(seed)
    n = len(L)
    t = nn(L) if kind != "random start" else r.sample(range(n), n)
    t = two_opt(t, L)
    v = ln(t, L)
    top = v
    for _ in range(16):
        p = r.randrange(n)
        q = t[p:] + t[:p]
        a, b, c = sorted(
            r.sample(range(1, n if kind == "wide kick" else 26), 3)
        )
        s = q[:a] + q[b:c] + q[a:b] + q[c:]
        if kind != "no 2-opt after kick":
            s = two_opt(s, L)
        u = ln(s, L)
        if u < v or kind == "accept everything":
            t, v = s, u
        top = min(top, v)
    return top

kinds = [
    "complete method",
    "random start",
    "wide kick",
    "accept everything",
    "no 2-opt after kick",
]
Z = np.array(
    [
        [np.mean([variant(k, L, s) for s in range(4)]) for k in kinds]
        for L in LL
    ]
)
Z = Z / Z[:, :1] - 1
for j, k in enumerate(kinds):
    print(f"{k:22} change against the complete method {Z[:, j].mean():+.2%}")

import highspy

def mip(seed, inst):
    r = np.random.default_rng(inst)
    n, m = 40, 8
    w, v = r.integers(5, 60, (m, n)).astype(float), r.integers(
        20, 90, n
    ).astype(float)
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("random_seed", seed)
    x = h.addBinaries(n)
    [
        h.addConstr(
            h.qsum(w[i, j] * x[j] for j in range(n)) <= w[i].sum() / 3
        )
        for i in range(m)
    ]
    h.maximize(h.qsum(v[j] * x[j] for j in range(n)))
    return h.getInfo().mip_node_count

for inst in range(3):
    c = [mip(s, inst) for s in range(8)]
    print(
        f"instance {inst}: nodes with 8 seeds {sorted(c)}   largest / smallest = {max(c) / max(1, min(c)):.1f}"
    )

r = np.random.default_rng(3)
found = 0
for study in range(400):
    p = np.sort([wilcoxon(x).pvalue for x in r.normal(0, 1, (20, 25))])
    found += p[0] < 0.05 / 20
print(f"with Holm: false success in {found / 400:.1%} of the studies")
for name, part in (
    ("clustered", slice(0, None, 2)),
    ("uniform", slice(1, None, 2)),
):
    print(
        name, {k: f"{G[part, m].mean():.2%}" for m, k in enumerate(methods)}
    )
