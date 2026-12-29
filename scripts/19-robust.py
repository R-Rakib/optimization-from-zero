# Chapter 19: Robust and Distributionally Robust Optimisation
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np

rng = np.random.default_rng(2)
n = 40
value = rng.integers(20, 60, n).astype(float)
weight = rng.integers(10, 40, n).astype(float)
dev = (weight * rng.uniform(0.1, 0.5, n)).round(1)
CAP = 500.0

def robust(gamma):
    h = highspy.Highs()
    h.silent()
    x, p, z = h.addBinaries(n), h.addVariables(n, lb=0), h.addVariable(lb=0)
    h.addConstr(
        h.qsum(weight[j] * x[j] + p[j] for j in range(n)) + float(gamma) * z
        <= CAP
    )
    for j in range(n):
        h.addConstr(z + p[j] >= dev[j] * x[j])
    h.maximize(h.qsum(value[j] * x[j] for j in range(n)))
    return (
        h.getObjectiveValue(),
        np.array([h.val(x[j]) for j in range(n)]).round(),
    )

real = weight + dev * rng.uniform(-1, 1, (20_000, n))
base = robust(0)[0]
print("Gamma   value   price of robustness   truck overloaded")
for g in (0, 1, 2, 4, 6, 10, 40):
    v, x = robust(g)
    print(
        f"{g:5} {v:7.0f} {1 - v / base:14.1%} {(real @ x > CAP).mean():18.2%}"
    )

import matplotlib.pyplot as plt

g = np.random.default_rng(9)
I, J = 12, 7
A_, B_ = g.uniform(0, 60, (I, 2)), g.uniform(0, 60, (J, 2))
c = np.linalg.norm(A_[:, None] - B_[None], axis=2).round(1)
nom = g.integers(20, 60, I).astype(float)
up = (nom * 0.6).round()
f = g.uniform(1500, 3000, J).round()
cap = g.integers(120, 240, J).astype(float)
PEN = 120.0

def enemy(y, G):
    """Worst demand for open capacity y: dual of the shipping problem, with z = which demands jump."""
    h = highspy.Highs()
    h.silent()
    z = h.addBinaries(I)
    pi, w = h.addVariables(I, lb=0, ub=PEN), h.addVariables(I, lb=0)
    mu = h.addVariables(J, lb=0)
    h.addConstr(h.qsum(z[i] for i in range(I)) <= G)
    for i in range(I):
        h.addConstr(1 * w[i] <= PEN * z[i])
        h.addConstr(1 * w[i] <= pi[i])
        [h.addConstr(pi[i] - mu[j] <= c[i, j]) for j in range(J)]
    h.maximize(
        h.qsum(nom[i] * pi[i] + up[i] * w[i] for i in range(I))
        - h.qsum(float(cap[j] * y[j]) * mu[j] for j in range(J))
    )
    return h.getObjectiveValue(), nom + up * np.array(
        [round(h.val(z[i])) for i in range(I)]
    )

def ccg(G, log=False):
    h = highspy.Highs()
    h.silent()
    y, eta = h.addBinaries(J), h.addVariable(lb=0)
    ub, hist = np.inf, []
    d = nom.copy()
    while True:
        x, u = h.addVariables(I, J, lb=0), h.addVariables(
            I, lb=0
        )  # new shipping variables for the new demand case
        for i in range(I):
            h.addConstr(
                h.qsum(x[i, j] for j in range(J)) + u[i] >= float(d[i])
            )
        for j in range(J):
            h.addConstr(h.qsum(x[i, j] for i in range(I)) <= cap[j] * y[j])
        h.addConstr(
            eta
            >= h.qsum(c[i, j] * x[i, j] for i in range(I) for j in range(J))
            + h.qsum(PEN * u[i] for i in range(I))
        )
        h.minimize(h.qsum(f[j] * y[j] for j in range(J)) + eta)
        lb = h.getObjectiveValue()
        yb = np.array([round(h.val(y[j])) for j in range(J)], float)
        worst, d = enemy(yb, G)
        if f @ yb + worst < ub:
            ub, keep = f @ yb + worst, yb
        hist.append((lb, ub))
        if ub - lb < 1e-4 * ub:
            return ub, keep, hist

v, y4, hist = ccg(4)
H = np.array(hist)
plt.plot(H[:, 1], "o-", label="best worst case")
plt.plot(H[:, 0], "o-", label="bound")
plt.xlabel("Round")
plt.ylabel("Cost")
plt.xticks(range(len(H)))
plt.legend()
plt.show()
print(
    "rounds:",
    len(hist),
    " enemy scenarios used:",
    len(hist),
    "of",
    sum(__import__('math').comb(12, k) for k in range(5)),
)
for G in (0, 2, 4, 12):
    v, yy, _ = ccg(G)
    print(
        f"Gamma {G:2}: open {np.where(yy)[0].tolist()}, building cost {f @ yy:6.0f}, cost at nominal demand {f @ yy + enemy(yy, 0)[0]:7.0f}, worst case with 4 jumps {f @ yy + enemy(yy, 4)[0]:7.0f}"
    )

import cvxpy as cp

g = np.random.default_rng(1)
k = 10
mu = np.linspace(8, 14, k)
sd = np.linspace(6, 12, k)

def sample(N, r):
    return (
        mu
        + sd * r.standard_t(4, (N, k)) / 2**0.5
        + 2 * r.standard_normal((N, 1))
    )

x, t = cp.Variable(k, nonneg=True), cp.Variable()
data, eps = cp.Parameter((30, k)), cp.Parameter(nonneg=True)
problem = cp.Problem(
    cp.Minimize(
        t
        + cp.sum(cp.pos(data @ x - t)) / (30 * 0.1)
        + eps / 0.1 * cp.norm(x, 2)
    ),
    [cp.sum(x) == 1],
)
test = sample(100_000, np.random.default_rng(77))
radii = [0, 0.1, 0.3, 1, 3, 10]
tab = np.zeros((40, len(radii), 2))
for rep in range(40):
    data.value = sample(30, g)
    for a, e in enumerate(radii):
        eps.value = e
        problem.solve(solver=cp.CLARABEL)
        loss = test @ x.value
        q = np.quantile(loss, 0.9)
        tab[rep, a] = (
            loss[loss >= q].mean(),
            t.value
            + np.maximum(data.value @ x.value - t.value, 0).mean() / 0.1,
        )
M = tab.mean(0)
plt.plot(range(len(radii)), M[:, 0], "o-", label="real risk on new data")
plt.plot(
    range(len(radii)), M[:, 1], "o--", label="risk that the data promised"
)
plt.xticks(range(len(radii)), radii)
plt.xlabel("Radius (how little we trust the data)")
plt.ylabel("Worst 10% of the cost")
plt.legend()
plt.show()
print("radius:       ", radii)
print("promised risk:", M[:, 1].round(1))
print("real risk:    ", M[:, 0].round(1))

for extra in (0, 0.05, 0.1, 0.15):
    h = highspy.Highs()
    h.silent()
    x_ = h.addBinaries(n)
    h.addConstr(
        h.qsum(float(weight[j] * (1 + extra)) * x_[j] for j in range(n))
        <= CAP
    )
    h.maximize(h.qsum(value[j] * x_[j] for j in range(n)))
    s = np.array([h.val(x_[j]) for j in range(n)]).round()
    print(
        f"weights +{extra:3.0%}: value {h.getObjectiveValue():.0f}, overloaded {(real @ s > CAP).mean():.2%}"
    )
