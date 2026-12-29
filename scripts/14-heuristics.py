# Chapter 14: Heuristics and Metaheuristics
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import random, time
import highspy
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(21)
n = 60
P = rng.uniform(0, 100, (n, 2))
D = np.linalg.norm(P[:, None] - P[None], axis=2)
L = D.tolist()
length = lambda t: sum(L[t[i - 1]][t[i]] for i in range(len(t)))

def exact(D):
    k = len(D)
    h = highspy.Highs()
    h.silent()
    E = [(i, j) for i in range(k) for j in range(i + 1, k)]
    x = {e: h.addBinary() for e in E}
    for i in range(k):
        h.addConstr(
            h.qsum(x[min(i, j), max(i, j)] for j in range(k) if j != i) == 2
        )
    while True:
        h.minimize(h.qsum(D[e] * v for e, v in x.items()))
        comp = list(
            nx.connected_components(
                nx.Graph([e for e in E if h.val(x[e]) > 0.5])
            )
        )
        if len(comp) == 1:
            return h.getObjectiveValue()
        for S in comp:
            h.addConstr(
                h.qsum(
                    x[min(i, j), max(i, j)]
                    for i in S
                    for j in range(k)
                    if j not in S
                )
                >= 2
            )

best = exact(D)
gap = lambda v: f"{v:7.1f}  ({v / best - 1:+.1%})"
print("optimum:", round(best, 1))

def nearest(start=0):
    t, left = [start], set(range(n)) - {start}
    while left:
        c = min(left, key=lambda j: L[t[-1]][j])
        t.append(c)
        left.remove(c)
    return t

def two_opt(t):
    t, better = t[:], True
    while better:
        better = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b, c, d = t[i - 1], t[i], t[j], t[(j + 1) % n]
                if L[a][c] + L[b][d] < L[a][b] + L[c][d] - 1e-9:
                    t[i : j + 1] = t[i : j + 1][::-1]
                    better = True
    return t

g = nearest()
l = two_opt(g)
print("nearest neighbour:", gap(length(g)))
print("+ 2-opt:          ", gap(length(l)))

def anneal(steps=200_000, T0=30.0, T1=0.05, seed=0, trace=None):
    r = random.Random(seed)
    t = nearest()
    cur = low = length(t)
    keep = t[:]
    for k in range(steps):
        T = T0 * (T1 / T0) ** (k / steps)
        i, j = sorted(r.sample(range(1, n), 2))
        a, b, c, d = t[i - 1], t[i], t[j], t[(j + 1) % n]
        delta = L[a][c] + L[b][d] - L[a][b] - L[c][d]
        if delta < 0 or r.random() < 2.718281828 ** (-delta / T):
            t[i : j + 1] = t[i : j + 1][::-1]
            cur += delta
            if cur < low - 1e-9:
                low, keep = cur, t[:]
        if trace is not None and k % 500 == 0:
            trace.append(cur)
    return keep

trace = []
s = anneal(trace=trace)
plt.plot(np.arange(len(trace)) / 2, trace, lw=1)
plt.axhline(best, ls="--", color="C1")
plt.xlabel("Steps (thousand)")
plt.ylabel("Length")
plt.show()
print("simulated annealing:", gap(length(s)))

def tabu(iters=600, tenure=12, seed=0):
    r = random.Random(seed)
    t = two_opt(nearest())
    cur = low = length(t)
    keep, forbidden = t[:], {}
    for k in range(iters):
        move = (1e9,)
        for i in range(1, n - 1):
            a, b = t[i - 1], t[i]
            for j in range(i + 1, n):
                c, d = t[j], t[(j + 1) % n]
                delta = L[a][c] + L[b][d] - L[a][b] - L[c][d]
                if delta < move[0] and (
                    max(
                        forbidden.get((min(a, c), max(a, c)), 0),
                        forbidden.get((min(b, d), max(b, d)), 0),
                    )
                    <= k
                    or cur + delta < low - 1e-9
                ):
                    move = (delta, i, j, (a, b), (c, d))
        delta, i, j, e1, e2 = move
        t[i : j + 1] = t[i : j + 1][::-1]
        cur += delta
        for e in (e1, e2):
            forbidden[min(e), max(e)] = (
                k + tenure + r.randrange(6)
            )  # the removed roads may not return for a while
        if cur < low - 1e-9:
            low, keep = cur, t[:]
    return keep

print("tabu search:        ", gap(length(tabu())))

def genetic(pop=60, gens=250, seed=0, local=False):
    r = random.Random(seed)
    fix = two_opt if local else (lambda t: t)

    def rnd():
        t = list(range(n))
        r.shuffle(t)
        return fix(t)

    def cross(a, b):
        i, j = sorted(r.sample(range(n), 2))
        mid = a[i:j]
        s = set(mid)
        rest = [c for c in b if c not in s]
        return rest[:i] + mid + rest[i:]

    A = sorted(
        ((length(t), t) for t in (rnd() for _ in range(pop))),
        key=lambda q: q[0],
    )
    for _ in range(gens):
        kids = []
        for _ in range(pop // 2 if not local else 6):
            p, q = (
                min(r.sample(A, 3), key=lambda z: z[0])[1] for _ in range(2)
            )
            c = cross(p, q)
            if r.random() < 0.4:
                i, j = sorted(r.sample(range(n), 2))
                c[i:j] = c[i:j][::-1]
            c = fix(c)
            kids.append((length(c), c))
        A = sorted(A + kids, key=lambda q: q[0])
        u, B = set(), []
        for v, t in A:
            if round(v, 6) not in u:
                u.add(round(v, 6))
                B.append((v, t))  # no copies: they kill the diversity
        A = B[:pop]
    return A[0][1]

print("genetic algorithm:            ", gap(length(genetic())))
print(
    "genetic + 2-opt (memetic):    ",
    gap(length(genetic(pop=20, gens=40, local=True))),
)

def alns(iters=6000, seed=0, T0=6.0):
    r = random.Random(seed)
    t = nearest()
    cur = low = length(t)
    keep = t[:]

    def rand_(t, k):
        return set(r.sample(t, k))

    def worst_(t, k):
        s = sorted(
            range(n),
            key=lambda i: -(
                L[t[i - 1]][t[i]]
                + L[t[i]][t[(i + 1) % n]]
                - L[t[i - 1]][t[(i + 1) % n]]
            )
            * r.random() ** 0.5,
        )
        return {t[i] for i in s[:k]}

    def near_(t, k):
        c = r.choice(t)
        return set(sorted(t, key=lambda j: L[c][j])[:k])

    ops = [rand_, worst_, near_]
    w = [1.0] * 3
    used = [0] * 3
    for it in range(iters):
        o = r.choices(range(3), w)[0]
        out = ops[o](t, r.randint(4, 14))
        used[o] += 1
        new = [c for c in t if c not in out]
        out = list(out)
        r.shuffle(out)
        for c in out:
            k = min(
                range(len(new)),
                key=lambda i: L[new[i - 1]][c]
                + L[c][new[i]]
                - L[new[i - 1]][new[i]]
                + r.random() * 0.5,
            )
            new.insert(k, c)
        v = length(new)
        score = 0
        if v < cur - 1e-9:
            score = 2
        if v < cur or r.random() < 2.718281828 ** (
            -(v - cur) / (T0 * (1 - it / iters) + 1e-3)
        ):
            t, cur = new, v
        if v < low - 1e-9:
            low, keep, score = v, new[:], 5
        w[o] = max(
            0.1, 0.98 * w[o] + 0.02 * score * 5
        )  # good operators are called more often
    return keep, dict(zip(("random", "worst", "nearby"), used))

a, used = alns()
print("ALNS:               ", gap(length(a)), "  operators used:", used)

tests = {
    "2-opt, random starts": lambda s: min(
        (
            two_opt(random.Random(s * 100 + k).sample(range(n), n))
            for k in range(25)
        ),
        key=length,
    ),
    "annealing": lambda s: anneal(120_000, seed=s),
    "memetic": lambda s: genetic(20, 40, s, True),
    "ALNS": lambda s: alns(2500, s)[0],
}
R = {}
for name, f in tests.items():
    t0 = time.perf_counter()
    R[name] = [length(f(s)) for s in range(10)]
    sec = (time.perf_counter() - t0) / 10
    print(
        f"{name:22} mean gap {np.mean(R[name]) / best - 1:6.2%}   worst {max(R[name]) / best - 1:6.2%}"
    )
plt.boxplot(list(R.values()), tick_labels=list(R))
plt.axhline(best, ls="--", color="C1")
plt.ylabel("Length")
plt.show()

g = np.random.default_rng(3)
I, J = 500, 150
A_, B_ = g.uniform(0, 100, (I, 2)), g.uniform(0, 100, (J, 2))
c = np.linalg.norm(A_[:, None] - B_[None], axis=2)
q = g.integers(5, 35, I).astype(float)
cap = g.integers(150, 400, J).astype(float)
f = (cap * g.uniform(6, 9, J)).round()

def cflp(sites, seconds=20.0, relax=False):
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", seconds)
    h.setOptionValue("mip_rel_gap", 1e-4)
    h.setOptionValue("solve_relaxation", relax)
    allowed = np.full(J, np.inf)
    allowed[list(sites)] = 0
    near = np.argsort(c + allowed, axis=1)[
        :, :14
    ]  # the 14 nearest allowed sites of each customer
    y = {j: h.addBinary() for j in sites}
    x = {(i, int(j)): h.addVariable(lb=0) for i in range(I) for j in near[i]}
    for i in range(I):
        h.addConstr(h.qsum(x[i, int(j)] for j in near[i]) == 1)
    for j in sites:
        h.addConstr(
            h.qsum(q[i] * v for (i, k), v in x.items() if k == j)
            <= cap[j] * y[j]
        )
    for (i, j), v in x.items():
        h.addConstr(1 * v <= y[j])
    h.minimize(
        h.qsum(f[j] * v for j, v in y.items())
        + h.qsum(q[i] * c[i, j] * v for (i, j), v in x.items())
    )
    return h.getObjectiveValue(), {j: h.val(v) for j, v in y.items()}

lp, share = cflp(range(J), relax=True)
kernel = [j for j, v in share.items() if v > 1e-6]
print(f"LP bound {lp:.0f};  kernel: {len(kernel)} of {J} sites")
for sec in (5.0, 20.0):
    print(
        f"after {sec:2.0f} s:   kernel search {cflp(kernel, sec)[0] / lp - 1:6.2%} above the bound    whole model {cflp(range(J), sec)[0] / lp - 1:6.2%}"
    )

def ils(rounds=150, seed=0):
    r = random.Random(seed)
    t = two_opt(nearest())
    v = length(t)
    for _ in range(rounds):
        a_, b_, c_ = sorted(r.sample(range(1, n), 3))
        s = two_opt(t[:a_] + t[b_:c_] + t[a_:b_] + t[c_:])
        u = length(s)
        t, v = (s, u) if u < v else (t, v)
    return v

print(
    "iterated local search, 5 seeds:",
    [f"{ils(seed=s) / best - 1:.2%}" for s in range(5)],
)
for k in (10_000, 50_000, 200_000):
    print(
        f"annealing with {k:7,} steps: mean gap {np.mean([length(anneal(k, seed=s)) for s in range(5)]) / best - 1:.2%}"
    )
