# Chapter 29: From Prediction to Decision
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor as GB

rng = np.random.default_rng(0)

def days(n, r):
    x = np.c_[r.integers(0, 7, n), r.uniform(10, 36, n), r.integers(0, 2, n)]
    weekend = x[:, 0] >= 5
    m = 60 + 25 * weekend + 2.0 * np.maximum(x[:, 1] - 20, 0) + 15 * x[:, 2]
    return x, np.maximum(0, m + r.gamma(2, 6 + 9 * weekend) - 12)

X, y = days(1500, rng)
Xt, yt = days(20_000, rng)
price, cost = 50.0, 8.0
q = (price - cost) / price
profit = lambda o: (price * np.minimum(o, yt) - cost * o).mean()
kw = dict(n_estimators=150, max_depth=3, learning_rate=0.06, random_state=0)
mean = GB(**kw).fit(X, y)
quant = GB(loss="quantile", alpha=q, **kw).fit(X, y)
res = y - mean.predict(X)
from scipy.stats import norm

for n, o in {
    "order the predicted mean": mean.predict(Xt),
    "mean + z * sigma": mean.predict(Xt) + norm.ppf(q) * res.std(),
    "predict the quantile directly": quant.predict(Xt),
    "no features, one quantile": np.full(len(yt), np.quantile(y, q)),
}.items():
    print(
        f"{n:32} profit per day {profit(o):7.1f}   mean error {np.abs(o - yt).mean():5.1f}"
    )

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(200, min_samples_leaf=15, random_state=0).fit(X, y)
leaf, lt = rf.apply(X), rf.apply(Xt[:3000])

def weighted_quantile(l):
    w = np.zeros(len(y))
    [
        np.add.at(
            w, np.where(leaf[:, t] == l[t])[0], 1 / (leaf[:, t] == l[t]).sum()
        )
        for t in range(0, 200, 4)
    ]
    o = np.argsort(y)
    c = w[o].cumsum() / w.sum()
    return y[o][np.searchsorted(c, q)]

o = np.array([weighted_quantile(l) for l in lt[:1500]])
pr = lambda o_: (price * np.minimum(o_, yt[:1500]) - cost * o_).mean()
print(
    "on the same 1,500 days:  similar days %.1f   direct quantile %.1f   perfect knowledge %.1f"
    % (pr(o), pr(quant.predict(Xt[:1500])), pr(yt[:1500]))
)

G = 5
edges = [((i, j), (i, j + 1)) for i in range(G) for j in range(G - 1)] + [
    ((i, j), (i + 1, j)) for i in range(G - 1) for j in range(G)
]
pos = {e: k for k, e in enumerate(edges)}

def path(C):
    """Shortest path for many cost vectors at once. Returns yes/no per street."""
    n = len(C)
    V, via = {(0, 0): np.zeros(n)}, {}
    for s in range(1, 2 * G - 1):
        for i in range(G):
            j = s - i
            if 0 <= j < G:
                L = (
                    V[i, j - 1] + C[:, pos[(i, j - 1), (i, j)]]
                    if j
                    else np.full(n, 1e18)
                )
                U = (
                    V[i - 1, j] + C[:, pos[(i - 1, j), (i, j)]]
                    if i
                    else np.full(n, 1e18)
                )
                via[i, j] = L <= U
                V[i, j] = np.minimum(L, U)
    x = np.zeros_like(C)
    I, J, r = np.full(n, G - 1), np.full(n, G - 1), np.arange(n)
    for _ in range(2 * G - 2):
        left = np.array([via[i, j][k] for k, (i, j) in enumerate(zip(I, J))])
        x[
            r,
            [
                pos[((i, j - 1) if l else (i - 1, j)), (i, j)]
                for i, j, l in zip(I, J, left)
            ],
        ] = 1
        J, I = J - left, I - ~left
    return x

def world(n, deg, r, B):
    Z = r.standard_normal((n, 5))
    return np.c_[Z, np.ones(n)], (
        ((Z @ B.T) / 5**0.5 + 3) ** deg / 3.5**deg + 0.1
    ) * r.uniform(0.75, 1.25, (n, len(edges)))

def regret(W, Z, C):
    return ((C * path(Z @ W)).sum(1) - (C * path(C)).sum(1)).sum() / (
        C * path(C)
    ).sum(1).sum()

def train_spo(Z, C, W, epochs=150, lr=0.3):
    W = W.copy()
    xs = path(C)
    r = np.random.default_rng(1)
    avg = np.zeros_like(W)
    m = 0
    for e in range(epochs):
        for b in np.array_split(r.permutation(len(Z)), max(1, len(Z) // 64)):
            P = Z[b] @ W
            W -= (
                lr
                / (1 + e / 15)
                * 2
                / len(b)
                * Z[b].T
                @ (xs[b] - path(2 * P - C[b]))
            )
        if e >= epochs // 2:
            avg += W
            m += 1
    return avg / m

tab = {}
for deg in (1, 2, 4, 6):
    R = []
    for s in range(6):
        r = np.random.default_rng(s)
        B = r.binomial(1, 0.5, (len(edges), 5)).astype(float)
        Z, C = world(500, deg, r, B)
        Zt, Ct = world(1500, deg, r, B)
        ls = np.linalg.lstsq(Z, C, rcond=None)[0]
        sp = train_spo(Z, C, ls)
        R.append(
            (
                regret(ls, Zt, Ct),
                regret(sp, Zt, Ct),
                ((Zt @ ls - Ct) ** 2).mean(),
                ((Zt @ sp - Ct) ** 2).mean(),
            )
        )
    tab[deg] = np.mean(R, 0)
    print(
        f"curvature {deg}: regret  least squares {tab[deg][0]:6.2%}  SPO+ {tab[deg][1]:6.2%}      squared error  {tab[deg][2]:6.2f}   {tab[deg][3]:6.2f}"
    )
d = list(tab)
plt.plot(d, [100 * tab[k][0] for k in d], "o-", label="least squares")
plt.plot(d, [100 * tab[k][1] for k in d], "o-", label="SPO+")
plt.xlabel("Curvature of the real world")
plt.ylabel("Regret (%)")
plt.legend()
plt.show()

r = np.random.default_rng(3)
c0 = r.uniform(1, 3, len(edges))
target = path(r.uniform(1, 3, (1, len(edges))))[0]

def soft_path(c, sig=0.4, M=4000, seed=0):
    xi = np.random.default_rng(seed).standard_normal((M, len(c)))
    x = path(c + sig * xi)
    return (
        x.mean(0),
        -(x[:, :, None] * -xi[:, None, :]).mean(0) / sig,
    )  # mean path and its derivative

c = c0.copy()
print(
    "hard path agrees with the wish on",
    int((path(c[None])[0] * target).sum()),
    "of 8 streets",
)
for k in range(40):
    x, J = soft_path(c, seed=k)
    c -= (
        0.6 * J.T @ (x - target)
    )  # change costs until the wanted path becomes the shortest
print(
    "after 40 gradient steps:         ",
    int((path(c[None])[0] * target).sum()),
    "of 8 streets",
)

for N in (50, 200, 1000):
    R = []
    for s in range(5):
        r = np.random.default_rng(100 + s)
        B = r.binomial(1, 0.5, (len(edges), 5)).astype(float)
        Z, C = world(N, 6, r, B)
        Zt, Ct = world(1500, 6, r, B)
        ls = np.linalg.lstsq(Z, C, rcond=None)[0]
        R.append((regret(ls, Zt, Ct), regret(train_spo(Z, C, ls), Zt, Ct)))
    a, b = np.mean(R, 0)
    print(f"{N:5} samples: least squares {a:6.2%}   SPO+ {b:6.2%}")
