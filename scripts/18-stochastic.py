# Chapter 18: Stochastic Programming
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np

rng = np.random.default_rng(3)
P, R = 3, 5
build = np.array([22.0, 18, 25])
ship = rng.uniform(3, 20, (P, R)).round(1)
mean = np.array([80.0, 60, 100, 50, 70])
MARKET = 75.0

def scenarios(S, seed):
    g = np.random.default_rng(seed)
    common = g.normal(0, 0.25, (S, 1))
    return np.maximum(0, mean * (1 + common + g.normal(0, 0.25, (S, R))))

def two_stage(D, prob=None, x_fixed=None, risk=0.0, alpha=0.95):
    """D: scenarios x regions. risk = 0: average cost. risk = 1: only CVaR."""
    S = len(D)
    prob = np.full(S, 1 / S) if prob is None else prob
    h = highspy.Highs()
    h.silent()
    x = [
        h.addVariable(
            lb=0 if x_fixed is None else float(x_fixed[p]),
            ub=1e4 if x_fixed is None else float(x_fixed[p]),
        )
        for p in range(P)
    ]
    rec = []
    for s in range(S):
        y, u = h.addVariables(P, R, lb=0), h.addVariables(R, lb=0)
        for p in range(P):
            h.addConstr(h.qsum(y[p, r] for r in range(R)) <= x[p])
        for r in range(R):
            h.addConstr(
                h.qsum(y[p, r] for p in range(P)) + u[r] >= float(D[s, r])
            )
        rec.append(
            h.qsum(ship[p, r] * y[p, r] for p in range(P) for r in range(R))
            + h.qsum(MARKET * u[r] for r in range(R))
        )
    first = h.qsum(build[p] * x[p] for p in range(P))
    mean_ = first + h.qsum(float(prob[s]) * rec[s] for s in range(S))
    obj = mean_
    if risk:
        t, z = h.addVariable(lb=-1e6), h.addVariables(S, lb=0)
        for s in range(S):
            h.addConstr(z[s] >= first + rec[s] - t)
        obj = (1 - risk) * mean_ + risk * (
            t + h.qsum(float(prob[s]) / (1 - alpha) * z[s] for s in range(S))
        )
    h.minimize(obj)
    base = h.val(first)
    return (
        h.getObjectiveValue(),
        np.array([h.val(v) for v in x]),
        np.array([base + h.val(e) for e in rec]),
    )

D = scenarios(200, 1)
v, x, costs = two_stage(D)
print("capacity now:", x.round(1), "  expected cost:", round(v, 1))

ev, x_ev, _ = two_stage(D.mean(0, keepdims=True))
eev = two_stage(D, x_fixed=x_ev)[0]
ws = np.mean([two_stage(D[s : s + 1])[0] for s in range(len(D))])
print(f"what the average model promises:        {ev:8.1f}")
print(
    f"what its plan really costs (EEV):      {eev:8.1f}   capacity {x_ev.round(1)}"
)
print(
    f"stochastic plan (RP):                  {v:8.1f}   capacity {x.round(1)}"
)
print(f"with a crystal ball (WS):              {ws:8.1f}")
print(
    f"VSS = {eev - v:.1f} ({(eev - v) / v:.1%})   EVPI = {v - ws:.1f} ({(v - ws) / v:.1%})"
)

def saa(N, reps=8):
    low = [two_stage(scenarios(N, 100 + k)) for k in range(reps)]
    test = scenarios(1500, 999)
    xs = low[0][1]
    big = two_stage(test, x_fixed=xs)
    L = np.array([l[0] for l in low])
    return (
        L.mean(),
        L.std(ddof=1) / reps**0.5,
        big[0],
        big[2].std() / 1500**0.5,
        np.std([l[1].sum() for l in low]),
    )

for N in (5, 25, 100):
    a, sa, b, sb, sp = saa(N)
    print(
        f"N = {N:3}: lower bound {a:7.1f} ± {2 * sa:5.1f}   real cost of a plan {b:7.1f} ± {2 * sb:5.1f}   plans vary by ± {sp:4.1f} units"
    )

import matplotlib.pyplot as plt

tail = lambda c: np.sort(c)[-max(1, len(c) // 20) :].mean()
test = scenarios(1500, 7)
fig, ax = plt.subplots(figsize=(6.8, 3))
for lam in (0, 0.5, 1):
    xr = two_stage(D, risk=lam)[1]
    c = two_stage(test, x_fixed=xr)[2]
    ax.hist(c, bins=50, histtype="step", lw=2, label=f"weight of risk {lam}")
    print(
        f"weight {lam:3}: capacity {xr.sum():6.1f}   average cost {c.mean():8.1f}   worst 5% {tail(c):8.1f}"
    )
ax.set_xlabel("Cost on new scenarios")
ax.set_ylabel("Count")
ax.legend()
plt.show()

from sklearn.cluster import KMeans

full = scenarios(2000, 5)
test2 = scenarios(1500, 8)
for k in (3, 10, 30):
    km = KMeans(k, n_init=3, random_state=0).fit(full)
    xk = two_stage(km.cluster_centers_, np.bincount(km.labels_) / 2000)[1]
    xm = two_stage(full[:k])[1]
    print(
        f"{k:2} scenarios:  clustered {two_stage(test2, x_fixed=xk)[0]:7.1f}    first {k:2} samples {two_stage(test2, x_fixed=xm)[0]:7.1f}"
    )

import cvxpy as cp

S = 8
Ds = scenarios(S, 21)
xs, w, xb, rho = [], np.zeros((S, P)), np.zeros(P), 0.25
X_, Y_, U_ = (
    cp.Variable(P, nonneg=True),
    cp.Variable((P, R), nonneg=True),
    cp.Variable(R, nonneg=True),
)
dd, ww, bb = cp.Parameter(R), cp.Parameter(P), cp.Parameter(P)
base = build @ X_ + cp.sum(cp.multiply(ship, Y_)) + MARKET * cp.sum(U_)
prob = cp.Problem(
    cp.Minimize(base + ww @ X_ + rho / 2 * cp.sum_squares(X_ - bb)),
    [cp.sum(Y_, axis=1) <= X_, cp.sum(Y_, axis=0) + U_ >= dd],
)
track = []
for k in range(60):
    Xs = []
    for s in range(S):
        dd.value, ww.value, bb.value = Ds[s], w[s], xb
        prob.solve(solver=cp.CLARABEL)
        Xs.append(X_.value.copy())
    Xs = np.array(Xs)
    xb = Xs.mean(0)
    w += rho * (Xs - xb)
    track.append(Xs.sum(1))
exact = two_stage(Ds)
plt.plot(track, lw=1.2)
plt.axhline(exact[1].sum(), ls="--", color="black")
plt.xlabel("Round")
plt.ylabel("Total capacity")
plt.show()
print(
    "exact:",
    exact[1].round(1),
    round(exact[0], 1),
    "   progressive hedging:",
    xb.round(1),
    round(two_stage(Ds, x_fixed=xb)[0], 1),
)

for MARKET in (30.0, 75.0, 200.0):
    v, x, _ = two_stage(D)
    xe = two_stage(D.mean(0, keepdims=True))[1]
    e = two_stage(D, x_fixed=xe)[0]
    print(
        f"market price {MARKET:5}: capacity {x.sum():6.1f}   VSS {(e - v) / v:.1%}"
    )
MARKET = 75.0
g = np.random.default_rng(1)
ind = np.maximum(0, mean * (1 + g.normal(0, 0.25 * 2**0.5, (200, R))))
print(
    "independent regions: capacity",
    two_stage(ind)[1].sum().round(1),
    "  cost",
    round(two_stage(ind)[0], 1),
)
