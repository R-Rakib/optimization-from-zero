# Chapter 17: Dynamic Programming and Decisions Over Time
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

from functools import lru_cache

need = [20, 35, 10, 44, 25, 12, 40, 18]
ORDER, HOLD = 60, 1

@lru_cache(None)
def V(t):
    if t == len(need):
        return 0, None
    options, storage = [], 0
    for end in range(
        t + 1, len(need) + 1
    ):  # order now for the weeks t .. end-1
        storage += HOLD * (end - 1 - t) * need[end - 1]
        options.append((ORDER + storage + V(end)[0], end))
    return min(options)

t, plan = 0, []
while t < len(need):
    e = V(t)[1]
    plan.append((f"week {t + 1}", sum(need[t:e])))
    t = e
print("best cost", V(0)[0], " orders:", plan)
print(
    "order every week:",
    ORDER * len(need),
    "   order everything at once:",
    ORDER + sum(HOLD * i * d for i, d in enumerate(need)),
)

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson

MAX, K, unit, hold, lost, gamma = 40, 40.0, 10.0, 2.0, 45.0, 0.98
pmf = poisson.pmf(np.arange(60), 6)
pmf[-1] += 1 - pmf.sum()
y = np.arange(MAX + 1)
dem = np.arange(60)
left = np.maximum(
    y[:, None] - dem[None], 0
)  # y: stock after the order arrived
week = (
    pmf * (hold * left + lost * np.maximum(dem[None] - y[:, None], 0))
).sum(
    1
)  # expected cost of a week that begins with y

def value_iteration(tol=1e-6):
    V, rounds = np.zeros(MAX + 1), 0
    while True:
        after = week + gamma * (pmf * V[left]).sum(
            1
        )  # value of standing at y after ordering
        Q = np.where(
            y[None] >= y[:, None],
            K * (y[None] > y[:, None])
            + unit * (y[None] - y[:, None])
            + after[None],
            np.inf,
        )
        new = Q.min(1)
        rounds += 1
        if np.abs(new - V).max() < tol:
            return new, Q.argmin(1), rounds
        V = new

V_, up_to, rounds = value_iteration()
order = up_to - y
plt.step(y, order, where="mid", lw=2.5)
plt.xlabel("Stock at the start of the week")
plt.ylabel("Order")
plt.show()
s = int(np.where(order > 0)[0].max())
print(
    f"converged after {rounds} rounds. Rule: if stock <= {s}, fill up to {int(up_to[0])}"
)

def simulate(rule, weeks=200_000, seed=0):
    r = np.random.default_rng(seed)
    st, cost = 10, 0.0
    for d in r.poisson(6, weeks):
        u = rule(st)
        cost += (K if u else 0) + unit * u
        st += u
        cost += hold * max(st - d, 0) + lost * max(d - st, 0)
        st = max(st - d, 0)
    return cost / weeks

print(
    "optimal policy:           ",
    round(simulate(lambda q: int(order[q])), 2),
    "per week",
)
print(
    "always fill up to 12:     ", round(simulate(lambda q: max(0, 12 - q)), 2)
)
print(
    "order 20 when stock <= 3: ",
    round(simulate(lambda q: 20 if q <= 3 else 0), 2),
)

def policy_iteration():
    pol = np.full(MAX + 1, MAX)
    k = 0
    while True:
        k += 1
        P = np.zeros((MAX + 1, MAX + 1))
        c = np.zeros(MAX + 1)
        for q in range(MAX + 1):
            u = pol[q]
            np.add.at(P[q], left[u], pmf)
            c[q] = K * (u > q) + unit * (u - q) + week[u]
        V = np.linalg.solve(np.eye(MAX + 1) - gamma * P, c)
        after = week + gamma * (pmf * V[left]).sum(1)
        Q = np.where(
            y[None] >= y[:, None],
            K * (y[None] > y[:, None])
            + unit * (y[None] - y[:, None])
            + after[None],
            np.inf,
        )
        new = Q.argmin(1)
        if (new == pol).all():
            return V, pol, k
        pol = new

Vp, pol, k = policy_iteration()
print(
    "policy iteration needed",
    k,
    "rounds; same policy:",
    bool((pol == up_to).all()),
    "; largest difference in value:",
    f"{np.abs(Vp - V_).max():.4f}",
)

def perishable(cap=14, mean=4, waste=8.0, short=25.0, disc=0.97, sweeps=250):
    d = np.arange(20)
    p = poisson.pmf(d, mean)
    p[-1] += 1 - p.sum()
    a, b, u = np.meshgrid(
        range(cap + 1), range(cap + 1), range(cap + 1), indexing="ij"
    )
    V = np.zeros((cap + 1, cap + 1))
    C = np.zeros(a.shape)
    nxt = []
    for k, pk in zip(
        d, p
    ):  # a: expires tonight, b: tomorrow, u: ordered now, arrives tomorrow morning
        use_a = np.minimum(a, k)
        use_b = np.minimum(b, k - use_a)
        C += pk * (waste * (a - use_a) + short * (k - use_a - use_b))
        nxt.append((b - use_b, u))
    for _ in range(sweeps):
        Q = C + 1.0 * u + disc * sum(pk * V[n] for pk, n in zip(p, nxt))
        V = Q.min(2)
    return Q.argmin(2), V

pol3, V3 = perishable()
print("order, by (old units, fresh units):")
print("fresh:     ", *[f"{f:3}" for f in range(0, 11, 2)])
for o in (0, 3, 6):
    print(f"old = {o}:   ", *[f"{pol3[o, f]:3}" for f in range(0, 11, 2)])

def q_learning(steps, seed=0, lim=30):
    r = np.random.default_rng(seed)
    Q = np.zeros((lim + 1, lim + 1))
    n = np.zeros_like(Q)
    st = 10
    dm = r.poisson(6, steps)
    u1, rnd = r.random(steps), r.random(steps)
    for k in range(steps):
        lvl = (
            st + int(rnd[k] * (lim + 1 - st))
            if u1[k] < max(0.05, 1 - k / (steps * 0.7))
            else st + int(Q[st, st:].argmin())
        )
        c = (
            (K if lvl > st else 0)
            + unit * (lvl - st)
            + hold * max(lvl - dm[k], 0)
            + lost * max(dm[k] - lvl, 0)
        )
        s2 = max(lvl - dm[k], 0)
        n[st, lvl] += 1
        Q[st, lvl] += (c + gamma * Q[s2, s2:].min() - Q[st, lvl]) * min(
            1, 10 / (10 + n[st, lvl]) ** 0.8
        )
        st = s2
    return lambda q: int(Q[min(q, lim), min(q, lim) :].argmin())

opt = simulate(lambda q: int(order[q]))
for steps in (3_000, 30_000, 600_000):
    print(
        f"Q-learning after {steps:7,} weeks: {simulate(q_learning(steps)) / opt - 1:+.1%} above the optimal cost"
    )

for K_, lost_ in ((40.0, 45.0), (0.0, 45.0), (40.0, 100.0)):
    K, lost = K_, lost_
    week = (
        pmf * (hold * left + lost * np.maximum(dem[None] - y[:, None], 0))
    ).sum(1)
    _, u, _ = value_iteration(1e-4)
    o = u - y
    print(
        f"K = {K_:4}, lost sale = {lost_:5}: s = {int(np.where(o > 0)[0].max()):2}, S = {int(u[0])}"
    )
