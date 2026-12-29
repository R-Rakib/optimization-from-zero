# Chapter 13: Choosing Among Alternatives, AHP, TOPSIS, VIKOR
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import numpy as np
import pandas as pd

sup = pd.DataFrame(
    {
        "price": [52, 47, 60, 44, 55, 49],
        "quality": [88, 80, 95, 72, 90, 85],
        "days": [12, 15, 8, 20, 10, 14],
        "co2": [3.1, 3.8, 2.2, 4.5, 2.6, 3.0],
        "flexibility": [7, 6, 8, 4, 9, 6],
    },
    index=[f"Supplier {c}" for c in "ABCDEF"],
)
good = np.array([False, True, False, False, True])  # True: more is better
print(sup)

RI = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32}

def ahp(A):
    A = np.array(A, float)
    val, vec = np.linalg.eig(A)
    k = val.real.argmax()
    w = np.abs(vec[:, k].real)
    n = len(A)
    return w / w.sum(), (val[k].real - n) / (n - 1) / RI[n]

def from_upper(u, n):  # fill the matrix from the answers above the diagonal
    A = np.eye(n)
    A[np.triu_indices(n, 1)] = u
    return np.where(np.tril(np.ones((n, n)), -1) > 0, 1 / A.T.clip(1e-9), A)

A = from_upper([1 / 2, 2, 3, 3, 3, 4, 4, 2, 1, 1], 5)
w_ahp, cr = ahp(A)
print(
    dict(zip(sup.columns, w_ahp.round(3).tolist())),
    " consistency ratio",
    round(cr, 3),
)
bad = from_upper([5, 1 / 5, 3, 3, 5, 4, 4, 2, 1, 1], 5)
print("contradicting answers: consistency ratio", round(ahp(bad)[1], 2))

def entropy_weights(X):
    P = X / X.sum(0)
    E = -(P * np.log(P)).sum(0) / np.log(len(X))
    return (1 - E) / (1 - E).sum()

X = sup.values.astype(float)
w_ent = entropy_weights(X)
print(
    pd.DataFrame(
        {
            "AHP": w_ahp,
            "entropy": w_ent,
            "combined": (w_ahp * w_ent) / (w_ahp * w_ent).sum(),
        },
        index=sup.columns,
    ).round(3)
)

def topsis(X, w, good):
    V = w * X / np.sqrt((X**2).sum(0))
    best = np.where(good, V.max(0), V.min(0))
    worst = np.where(good, V.min(0), V.max(0))
    up, down = np.linalg.norm(V - best, axis=1), np.linalg.norm(
        V - worst, axis=1
    )
    return down / (up + down)

c = topsis(X, w_ahp, good)
print(
    pd.Series(c, sup.index).sort_values(ascending=False).round(3).to_string()
)

def vikor(X, w, good, v=0.5):
    best = np.where(good, X.max(0), X.min(0))
    worst = np.where(good, X.min(0), X.max(0))
    r = w * (best - X) / (best - worst)
    S, R = r.sum(1), r.max(1)
    Q = v * (S - S.min()) / (S.max() - S.min()) + (1 - v) * (R - R.min()) / (
        R.max() - R.min()
    )
    o = np.argsort(Q)
    DQ = 1 / (len(X) - 1)
    advantage = Q[o[1]] - Q[o[0]] >= DQ
    stable = o[0] in (S.argmin(), R.argmin())
    winners = (
        [o[0]]
        if advantage and stable
        else (
            [o[0], o[1]]
            if advantage
            else [i for i in o if Q[i] - Q[o[0]] < DQ]
        )
    )
    return S, R, Q, winners, advantage, stable

S, R, Q, win, adv, sta = vikor(X, w_ahp, good)
print(
    pd.DataFrame({"S": S, "R": R, "Q": Q, "TOPSIS": c}, index=sup.index)
    .sort_values("Q")
    .round(3)
)
print(
    "clear advantage:",
    bool(adv),
    "  stable:",
    bool(sta),
    "  compromise set:",
    [sup.index[i] for i in win],
)

import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
trials = 5000
wins = {"TOPSIS": np.zeros((6, 6)), "VIKOR": np.zeros((6, 6))}
for _ in range(trials):
    w = rng.dirichlet(w_ahp * 60)  # weights that scatter around our own
    for name, score in [
        ("TOPSIS", -topsis(X, w, good)),
        ("VIKOR", vikor(X, w, good)[2]),
    ]:
        wins[name][np.argsort(score), range(6)] += 1
fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.8))
for a, (name, M) in zip(ax, wins.items()):
    a.imshow(M / trials, cmap="YlOrRd")
    a.set_xticks(range(6), range(1, 7))
    a.set_yticks(range(6), list("ABCDEF"))
    a.set_xlabel("Place")
    a.set_title(name)
    a.grid(False)
plt.show()
for name, M in wins.items():
    i = M[:, 0].argmax()
    print(
        f"{name}: {sup.index[i]} is first in {M[i, 0] / trials:.0%} of the cases"
    )

words = {
    "low": (1, 2, 4),
    "medium": (3, 5, 7),
    "high": (6, 8, 9),
    "very high": (8, 9, 10),
}
votes = {
    "Supplier A": ["high", "medium", "high"],
    "Supplier C": ["very high", "high", "very high"],
    "Supplier D": ["low", "medium", "low"],
}
for s, v in votes.items():
    t = np.mean([words[q] for q in v], axis=0)
    print(f"{s}: range {t.round(2)}  middle {t.mean():.2f}")

def reversal_rate(rule, tries=3000, m=5, n=4, seed=0):
    g = np.random.default_rng(seed)
    bad = 0
    for _ in range(tries):
        Y = g.uniform(1, 100, (m, n))
        w = g.dirichlet(np.ones(n))
        good_ = np.ones(n, bool)
        before = np.argsort(-rule(Y, w, good_))
        worse = Y[g.integers(m)] * g.uniform(0.3, 0.95, n)
        after = np.argsort(-rule(np.vstack([Y, worse]), w, good_))
        bad += list(before) != [
            i for i in after if i < m
        ]  # the newcomer is dominated
    return bad / tries

fixed = lambda Y, w, g_: (Y / 100 * w).sum(1)
print(
    f"order of the old alternatives changes: TOPSIS {reversal_rate(topsis):.0%},  VIKOR {reversal_rate(lambda *a: -vikor(*a)[2]):.0%},  weighted sum with fixed scales {reversal_rate(fixed):.0%}"
)

import highspy

capacity, need = np.array([300, 500, 250, 600, 280, 400.0]), 900.0
rows = []
for eps in np.linspace(0, 1, 5):
    lo_, hi_ = 0, 0

    def solve(kind, floor=None):
        h = highspy.Highs()
        h.silent()
        q, y = h.addVariables(6, lb=0), h.addBinaries(6)
        h.addConstr(h.qsum(q[i] for i in range(6)) == need)
        h.addConstr(h.qsum(y[i] for i in range(6)) <= 4)
        for i in range(6):
            h.addConstr(1 * q[i] <= capacity[i] * y[i])
            h.addConstr(1 * q[i] >= 100 * y[i])
        cost, val = h.qsum(X[i, 0] * q[i] for i in range(6)), h.qsum(
            c[i] * q[i] for i in range(6)
        )
        if floor is not None:
            h.addConstr(val >= float(floor) - 1e-6)
        h.minimize(cost) if kind == "cost" else h.maximize(val)
        return h.val(cost), h.val(val), [round(h.val(q[i])) for i in range(6)]

    a_, b_ = solve("cost")[1], solve("value")[1]
    r = solve("cost", a_ + eps * (b_ - a_))
    rows.append((round(r[0]), round(r[1] / need, 3), r[2]))
print(
    pd.DataFrame(
        rows, columns=["cost", "average score", "order from A..F"]
    ).to_string(index=False)
)

for v in (0, 0.25, 0.5, 0.75, 1):
    print(
        "v =",
        v,
        [sup.index[i][-1] for i in np.argsort(vikor(X, w_ahp, good, v)[2])],
    )
mm = (X - X.min(0)) / (X.max(0) - X.min(0))
mm = np.where(good, mm, 1 - mm)
V = mm * w_ahp
up, dn = np.linalg.norm(V - w_ahp, axis=1), np.linalg.norm(V, axis=1)
print("vector scaling: ", [sup.index[i][-1] for i in np.argsort(-c)])
print(
    "min-max scaling:",
    [sup.index[i][-1] for i in np.argsort(-(dn / (up + dn)))],
)
k = [0, 1, 2, 4, 5]
print(
    "without D:      ",
    [sup.index[k[i]][-1] for i in np.argsort(-topsis(X[k], w_ahp, good))],
)
