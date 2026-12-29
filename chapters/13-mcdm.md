---
title: Choosing Among Alternatives, AHP, TOPSIS, VIKOR
part: 3
time: 60 min
lead: Ten suppliers, six criteria, one contract. Multi-criteria decision making turns opinions and data into a ranking that people can discuss. It is widely used, and widely misused.
goals: Get weights from people (AHP) and from data (entropy); Rank with TOPSIS and VIKOR; Test how stable a ranking is; Avoid the mistakes that reviewers look for
---
## A different kind of problem

In Chapter 12 the plans were unknown and had to be **found**. Here, the alternatives are on the table, and we must **choose**. Researchers call the field **MCDM** (multi-criteria decision making). Every method has the same three steps: a table of values, weights for the criteria, and a rule that turns both into a ranking.

```python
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
```

## Weights from people: AHP

Asking "give each criterion a weight" does not work well. People are better at **pairs**: is quality more important than price, and how much? Thomas Saaty's **Analytic Hierarchy Process** (1980) uses a scale from 1 (equal) to 9 (extremely more important).

{{w:ahp}}

The numbers form a matrix $A$ with $a_{ji} = 1/a_{ij}$. The weights are its main **eigenvector**. People contradict themselves, so AHP measures the **consistency ratio**. If $CR > 0.1$, ask again.

$$CI = \frac{\lambda_{max} - n}{n - 1}, \qquad CR = \frac{CI}{RI}$$

$RI$ is the average inconsistency of random answers, from a table.

```python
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
```

::: story The circle of friends
"Rahim is taller than Karim. Karim is taller than Salam. Salam is taller than Rahim." Something is wrong. In opinions such circles are common: price beats quality, quality beats speed, speed beats price. The consistency ratio detects them. It does not tell you who is wrong. It tells you to talk again.
:::

With several experts, take the **geometric** mean of their answers, not the ordinary mean. Only the geometric mean keeps $a_{ji} = 1/a_{ij}$.

## Weights from data: entropy

If all suppliers have the same price, the price cannot help to decide. The **entropy method** gives a high weight to criteria in which the alternatives differ.

$$p_{ij} = \frac{x_{ij}}{\sum_i x_{ij}}, \qquad E_j = -\frac{1}{\ln m}\sum_i p_{ij}\ln p_{ij}, \qquad w_j = \frac{1 - E_j}{\sum_k (1 - E_k)}$$

```python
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
```

::: warn Different is not the same as important
Entropy measures **variation**, not importance. If all suppliers have excellent safety, entropy gives safety almost no weight. That is right for telling them apart, and it is dangerous if someone reads it as "safety does not matter". Never write that entropy weights are "objective importance".
:::

## TOPSIS: near the best, far from the worst

**TOPSIS** (Hwang and Yoon, 1981) builds two imaginary suppliers: the **ideal** with the best value in each column, and the **anti-ideal** with the worst. A good alternative is near the first and far from the second.

$$v_{ij} = w_j\frac{x_{ij}}{\sqrt{\sum_i x_{ij}^2}}, \qquad C_i = \frac{S_i^-}{S_i^+ + S_i^-}$$

```python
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
```

## VIKOR: the compromise

**VIKOR** (Opricovic) looks at two kinds of regret: the **total** regret $S_i$ over all criteria, and the **largest single** regret $R_i$. The index $Q$ mixes both with $v = 0.5$. Smaller is better.

$$S_i = \sum_j w_j\frac{f_j^* - x_{ij}}{f_j^* - f_j^-}, \qquad R_i = \max_j\, w_j\frac{f_j^* - x_{ij}}{f_j^* - f_j^-}, \qquad Q_i = v\frac{S_i - S^*}{S^- - S^*} + (1 - v)\frac{R_i - R^*}{R^- - R^*}$$

It also has a rule of honesty that many papers forget. The first place is declared winner only if

1. its **advantage** is large enough: $Q_{(2)} - Q_{(1)} \ge \frac{1}{m - 1}$, and
2. it is also best in $S$ or in $R$ (**stability**).

If not, the result is a **set** of compromise solutions.

```python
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
```

## Which method is right?

There is no "correct" method, because the methods answer slightly different questions. Compare them with a **rank correlation**.

| Method | Idea | Watch out |
|---|---|---|
| Weighted sum (SAW) | add the scaled values | a very bad value can be hidden |
| **AHP** | pairwise comparisons | tiring with more than 7 criteria |
| **TOPSIS** | distance to ideal and anti-ideal | depends on the normalisation |
| **VIKOR** | average regret and worst regret | check the two conditions |
| **PROMETHEE, ELECTRE** | pairwise outranking | allow "cannot be compared" |
| **BWM** (Rezaei, 2015) | compare only with the best and the worst | fewer questions than AHP |
| **DEMATEL** | which criterion influences which? | needs a serious expert group |

## Is the ranking stable?

This is the most important part of an MCDM study. Weights are opinions. If a small change of opinion changes the winner, the ranking is not a result. It is noise.

```python cap="How often does each supplier take each place when the weights vary?"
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
```

"Supplier C is first in x% of 5,000 weightings" is a much stronger sentence than "Supplier C has a closeness of 0.71".

## Words in place of numbers: fuzzy sets

Experts say "rather important", not "3". A **triangular fuzzy number** $(l, m, u)$ stores a range: at least $l$, most likely $m$, at most $u$. The calculations of AHP or TOPSIS are then done with triangles, and the result is turned back into a number (**defuzzified**), for example as $(l + m + u)/3$.

```python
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
```

Be careful with the fashion. There are hundreds of papers with ever more exotic fuzzy sets (intuitionistic, Pythagorean, spherical, neutrosophic ...). Often the ranking is exactly the same as with plain numbers. Always compare with the simple method, and use the complicated one only if it changes a decision for an understandable reason.

## Going deeper: rank reversal, and joining MCDM with optimisation

**Rank reversal.** Add a new, clearly bad supplier, and the order of the **old** ones can change. In TOPSIS this happens because the ideal, the anti-ideal and the normalisation depend on who is on the list. Let us measure it.

```python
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
```

A dominated newcomer should not matter, and yet it does. The cure is to use **fixed reference points**: define the ideal and the anti-ideal from the application ("0 to 30 days"), not from the list. Then nothing changes when the list changes.

**From ranking to optimisation.** A ranking picks one winner. A company usually wants a **mix** of suppliers with capacities. A strong and simple combination: use the MCDM score $C_i$ as "value per unit", and put it as a second goal into a MILP (Chapter 12), with price as the first goal.

```python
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
```

**What reviewers ask.** Why these criteria? Who were the experts, and how many? Is the consistency reported? Are criteria counted twice (price and total cost)? Is there a comparison with at least two other methods and a real sensitivity analysis? If your study answers these five questions before they are asked, it is already better than most.

::: challenge
Take a published MCDM paper that prints its decision table. Reproduce the ranking. Then run 5,000 random weightings and test rank reversal by removing the last alternative. Write half a page about how strong the published conclusion is.
:::

::: quiz
Q: A consistency ratio of 0.25 means ...
- the weights are 25% accurate
+ the answers contradict each other too much, so ask again
- one quarter of the experts disagree
! The usual limit is 0.10.
Q: What do entropy weights measure?
- How important a criterion is to the company
+ How strongly the alternatives differ in a criterion
- How reliable the data are
! A vital criterion with equal values gets almost no weight.
Q: VIKOR's first place has only a tiny lead. What should you report?
- The first place as the winner
- Nothing
+ A set of compromise solutions
! The advantage condition fails, so several alternatives belong to the answer.
:::

::: try
1. Change $v$ in VIKOR from 0 to 1. When does the winner change?
2. Replace the normalisation in TOPSIS by min-max scaling. Is the order the same?
3. Remove Supplier D from the list. Does the order of the others change in TOPSIS?
:::

::: answer
```python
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
```
The last result is worth a long look. We removed the **worst** supplier, and the winner changed. This is rank reversal, in our own small table.
:::

::: papers
- T. L. Saaty (1990), *How to make a decision: The Analytic Hierarchy Process*, European Journal of Operational Research 48(1).
- S. Opricovic and G.-H. Tzeng (2004), *Compromise solution by MCDM methods: A comparative analysis of VIKOR and TOPSIS*, European Journal of Operational Research 156(2).
- J. Rezaei (2015), *Best-worst multi-criteria decision-making method*, Omega 53.
- Book: C.-L. Hwang and K. Yoon, *Multiple Attribute Decision Making* (Springer, 1981).
:::
