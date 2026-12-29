# Chapter 28: Waste, Relief and Blood, Logistics for People
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import numpy as np

rng = np.random.default_rng(6)
n = 45
P = np.vstack([[0, 0], rng.uniform(-10, 10, (n, 2))])
D = np.linalg.norm(P[:, None] - P[None], axis=2)
rate = np.r_[0, rng.gamma(2.2, 7, n)].clip(0, 45)
CAP = 900.0  # rate: % of a bin per day

def routes(todo, load):
    """Savings method (Chapter 9) for the chosen bins."""
    R = {i: [i] for i in todo}
    for s, i, j in sorted(
        (
            (D[0, i] + D[0, j] - D[i, j], i, j)
            for i in todo
            for j in todo
            if i < j
        ),
        reverse=True,
    ):
        a, b = R[i], R[j]
        if (
            a is b
            or i not in (a[0], a[-1])
            or j not in (b[0], b[-1])
            or load[a].sum() + load[b].sum() > CAP
        ):
            continue
        a = a[::-1] if a[0] == i else a
        b = b[::-1] if b[-1] == j else b
        new = a + b
        [R.__setitem__(k, new) for k in new]
    return [list(r) for r in {tuple(r) for r in R.values()}]

km = lambda rs: sum(D[a, b] for r in rs for a, b in zip([0] + r, r + [0]))

def city(policy, days=120, seed=1):
    r = np.random.default_rng(seed)
    fill = np.r_[0, r.uniform(0, 60, n)]
    dist = trips = over = visits = 0
    for t in range(days):
        fill[1:] += rate[1:] * r.gamma(6, 1 / 6, n)
        over += (fill > 100).sum()
        todo = policy(t, fill)
        if todo:
            rs = routes(todo, fill)
            dist += km(rs)
            trips += len(rs)
            visits += len(todo)
            fill[todo] = 0
        fill = np.minimum(fill, 160)
    return dist / days, over / days, visits / days

def fixed(k):
    return lambda t, f: list(range(1, n + 1)) if t % k == 0 else []

def threshold(h):
    return lambda t, f: [i for i in range(1, n + 1) if f[i] >= h]

def smart(must, may, detour):
    def pol(t, f):
        S = [i for i in range(1, n + 1) if f[i] + rate[i] * must > 100]
        pool = [
            i
            for i in range(1, n + 1)
            if i not in S and f[i] + rate[i] * (must + 1) > may
        ]
        while S and pool:  # add bins that are close and will be due soon
            i = min(pool, key=lambda i: min(D[i, j] for j in S) / f[i])
            pool.remove(i)
            if min(D[i, j] for j in S) < detour:
                S.append(i)
        return S

    return pol

for name, p in {
    "every 2 days, all bins": fixed(2),
    "every 3 days, all bins": fixed(3),
    "bins above 70%": threshold(70),
    "due soon": smart(1.6, 999, 0),
    "due soon + close neighbours": smart(1.6, 75, 2.5),
}.items():
    a, b, c = city(p)
    print(
        f"{name:28} {a:6.1f} km/day   {b:5.2f} overflowing bins/day   {c:5.1f} visits/day"
    )

import highspy
import pandas as pd

g = np.random.default_rng(3)
V, S = 16, 6
vil, dep = g.uniform(0, 100, (V, 2)), g.uniform(10, 90, (S, 2))
hrs = np.linalg.norm(vil[:, None] - dep[None], axis=2) / 12
people = g.integers(200, 1500, V).astype(float)
STOCK = 3000.0

def storms(k, seed):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        eye = r.uniform(0, 100, 2)
        hit = np.exp(-((np.linalg.norm(vil - eye, axis=1) / 35) ** 2))
        slow = 1 + 3 * np.exp(
            -(
                (
                    np.linalg.norm(
                        (vil[:, None] + dep[None]) / 2 - eye, axis=2
                    )
                    / 25
                )
                ** 2
            )
        )
        out.append((people * hit * r.uniform(0.6, 1), hrs * slow))
    return out

def relief(scen, goal, sites=3):
    """goal: 'time' = total hours, 'pain' = growing deprivation, 'fair' = worst served share, then time."""
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", 30.0)
    q = h.qsum
    y = h.addBinaries(S)
    s = h.addVariables(S, lb=0)
    h.addConstr(q(y[j] for j in range(S)) <= sites)
    h.addConstr(q(s[j] for j in range(S)) <= STOCK)
    obj = 0
    res = []
    for j in range(S):
        h.addConstr(1 * s[j] <= 1500 * y[j])
    for need, T in scen:
        x, u = h.addVariables(V, S, lb=0), h.addVariables(V, lb=0)
        for i in range(V):
            h.addConstr(q(x[i, j] for j in range(S)) + u[i] == float(need[i]))
        for j in range(S):
            h.addConstr(q(x[i, j] for i in range(V)) <= s[j])
        w = T if goal == "time" else (np.exp(0.22 * T) - 1) * 4
        cost = q(
            float(w[i, j]) * x[i, j] for i in range(V) for j in range(S)
        ) + (60 if goal == "time" else 200) * q(u[i] for i in range(V))
        if goal == "fair":
            t = h.addVariable(lb=0, ub=1)
            [h.addConstr(1 * u[i] <= float(need[i]) * t) for i in range(V)]
            cost = cost + 5e4 * t
        obj = obj + cost
        res.append((x, u, need, T))
    h.minimize(obj)
    share, wait, tot = [], [], 0
    for x, u, need, T in res:
        X = np.array([[h.val(x[i, j]) for j in range(S)] for i in range(V)])
        ok = need > 20
        share.append((X.sum(1)[ok] / need[ok]).min())
        hh = np.repeat(T[X > 1], np.maximum(1, X[X > 1] / 10).astype(int))
        wait.append(hh)
        tot += X.sum()
    w = np.concatenate(wait)
    return {
        "depots": [j for j in range(S) if h.val(y[j]) > 0.5],
        "served": tot / sum(k[2].sum() for k in res),
        "worst village served": np.mean(share),
        "mean hours": w.mean(),
        "95% of people within": np.quantile(w, 0.95),
    }

sc = storms(12, 1)
print(
    pd.DataFrame(
        {k: relief(sc, k) for k in ("time", "pain", "fair")}
    ).to_string(float_format=lambda v: f"{v:.2f}")
)

def blood(policy, transfer, days=20_000, life=4, seed=0):
    """Two hospitals, platelets. policy = daily target stock per hospital. transfer: move old units to the busy hospital."""
    r = np.random.default_rng(seed)
    mean = np.array([6.0, 1.2])
    st = np.zeros((2, life), int)
    waste = miss = moved = 0
    need_all = 0  # st[h, a]: units with a days left (a = 0: last day)
    for t in range(days):
        for k in range(2):
            st[k, life - 1] = max(
                0, policy[k] - st[k, : life - 1].sum()
            )  # fresh units arrive in the morning
        if transfer:
            m = (
                st[1, 0]
                if st[1].sum() - st[1, 0] >= 3
                else max(0, st[1, 0] - 1)
            )
            st[1, 0] -= m
            st[0, 0] += m
            moved += m
        need = r.poisson(mean)
        need_all += need.sum()
        for k in range(2):
            left = need[k]
            for a in range(life):
                u = min(left, st[k, a])
                st[k, a] -= u
                left -= u
            miss += left
        waste += st[:, 0].sum()
        st = np.c_[st[:, 1:], np.zeros(2, int)]
    return waste / days, miss / days, moved / days, need_all / days

print("target stock   lending   wasted/day   missing/day   moved/day")
for pol in ((9, 3), (10, 4), (12, 5)):
    for tr in (False, True):
        w, m, mv, _ = blood(pol, tr)
        print(f"{str(pol):12} {str(tr):>8} {w:11.3f} {m:12.3f} {mv:11.2f}")

import cvxpy as cp
import matplotlib.pyplot as plt

r = np.random.default_rng(5)
k = 8
need = r.uniform(40, 120, k)
effort = np.sort(r.uniform(1, 6, k))
BUDGET = 0.45 * (need * effort).sum()
gini = lambda u: np.abs(u[:, None] - u[None]).sum() / (
    2 * len(u) ** 2 * u.mean()
)
fig, ax = plt.subplots(figsize=(6.8, 3))
x = cp.Variable(k)
u = cp.multiply(x, 1 / need)
for j, a in enumerate((0, 1, 2, "max-min")):
    obj = (
        cp.sum(cp.multiply(need, u))
        if a == 0
        else (
            cp.sum(cp.log(u))
            if a == 1
            else -cp.sum(cp.inv_pos(u)) if a == 2 else cp.min(u)
        )
    )
    cp.Problem(
        cp.Maximize(obj), [x >= 0.001, x <= need, effort @ x <= BUDGET]
    ).solve(solver=cp.CLARABEL)
    s = x.value / need
    ax.bar(
        np.arange(k) + 0.2 * j - 0.3,
        100 * s,
        0.2,
        label=f"alpha = {a}" if a != "max-min" else a,
    )
    print(
        f"alpha {str(a):8} people served {x.value.sum() / need.sum():.0%}   worst group {s.min():4.0%}   Gini {gini(s):.2f}"
    )
ax.set_xlabel("Group, from easy to hard to reach")
ax.set_ylabel("Share served (%)")
ax.legend(fontsize=8)
plt.show()

for m_ in (1.0, 1.3, 1.6, 2.0, 2.5):
    a, b, c = city(smart(m_, 75, 2.5))
    print(f"must = {m_}: {a:6.1f} km/day, {b:5.2f} overflows/day")
print(
    "platelets, life 4 and 6 days: wasted per day",
    [round(float(blood((10, 4), False, life=k)[0]), 3) for k in (4, 6)],
)
