---
title: Computational Experiments That Convince
part: 6
time: 60 min
lead: "Our algorithm is better." Better on which instances, by how much, and how do you know that it was not luck? This chapter is about fair tests, honest statistics and clear figures.
goals: Design a fair experiment; Summarise times and gaps correctly; Use performance profiles and paired tests; Avoid the well-known ways of fooling yourself
---
## First the question, then the runs

Write the question before you start the computer. Three kinds are common.

1. **Is it faster or better?** (comparison)
2. **Which part makes it good?** (ablation)
3. **What does the solution tell us?** (managerial study)

Each needs a different experiment. A table with 200 rows and no question is not an experiment.

::: story The runner on the hill
A runner says: "I am faster than my brother." He ran downhill, with new shoes, on his best day, and chose the hill himself. If he wants to convince you, both must run several times, on several roads, with the same shoes, and somebody else should choose the roads.
:::

## Instances

- Use **public** instances if they exist: MIPLIB, TSPLIB, CVRPLIB, OR-Library, PSPLIB, Solomon.
- Your own generator needs a **seed**, a description, and realistic numbers. Publish it.
- Vary **one** property at a time: size, tightness of the capacity, cost ratio.
- Keep a separate set for tuning.

## A real comparison

We compare four TSP heuristics from Chapter 14 on 30 instances. Each gets the same number of improvement steps, and the random ones run with 5 seeds.

```python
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
```

## Pictures that tell the whole story

A **performance profile** (Dolan and Moré, 2002) shows for each method the share of instances on which it is within a factor $\tau$ of the best. Left side: how often is it the winner? Right side: how reliable is it?

```python cap="Read it from the left (who wins?) to the right (who never fails badly?)"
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
```

::: warn Averages of times
Running times are never averaged with the ordinary mean, because one long run hides everything. Use the **shifted geometric mean** with a shift such as 1 or 10 seconds. Unsolved instances do not disappear: count them at the time limit, and say how many there were.
:::

```python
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
```

(The five times in this last example are invented, to show the effect.)

## Is the difference real?

Both methods ran on the **same** instances, so the test must be **paired**: look at the differences. The **Wilcoxon signed-rank test** needs no normal distribution. But a p-value only says "probably not zero". Always give the **size** of the difference, with a confidence interval.

```python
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
```

The seeds are averaged first. Taking 30 × 5 = 150 values as independent would be cheating, because five runs on the same instance are not five instances.

If you compare many pairs, one will look significant by chance. The **Holm** correction protects you: the smallest p-value must beat 0.05 divided by the number of tests, the next one 0.05 divided by one less, and so on.

## How to fool yourself

```python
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
```

| Trap | Cure |
|---|---|
| Report only the winner of 20 variants | tell how many you tried; test the winner on **new** instances |
| Best of 10 seeds against the other's mean | same rule for both |
| Own method tuned, baseline with default settings | tune both with equal effort |
| Baseline reimplemented badly | use the author's code |
| Different computers | run everything yourself, on one machine, one thread |
| Leaving out failed instances | report them |

## Ablation: which part does the work?

Your method has five clever parts. Switch off **one at a time**, and measure. Often two parts do everything, and one part makes it worse. Remove it. The paper becomes shorter and stronger.

```python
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
```

Look at the second and third row. Without these two "clever" parts, the method is **better**. The author (me) liked the local kick, and the experiment does not. The part that really matters is the 2-opt after each kick. This is what an ablation is for.

## The managerial study

For applied papers, the numbers about the **solution** count more than the running times. Good questions: What does the present practice cost, compared with the model? At which parameter value does the best design **change** (tipping point)? Which assumption drives the result? A **tornado chart** (each input ±20%, sorted by effect) answers the last one in a single picture.

## Going deeper: time to target, variability and design

**Time-to-target plots.** For random heuristics, fix a target quality and run 100 times. Plot the share of runs that reached the target by time $t$. These curves show the full behaviour, and tell you whether restarts help.

**Performance variability of solvers.** Change the seed of a MILP solver, or permute the rows, and the time can change by a large factor, although mathematically nothing happened. So a 10% gain on 5 instances means nothing. Use at least three to five seeds, and many instances.

```python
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
```

**Design of experiments.** With four factors at three levels there are 81 combinations. A **fractional factorial** or a **Latin hypercube** design needs far fewer. Fit a simple regression to the results: which factor and which **interaction** matter? This is the honest version of "sensitivity analysis", which usually changes one factor at a time and misses all interactions.

**Bayesian comparison** answers the question that people really ask: "What is the probability that A is better than B by more than 0.5%?" Benavoli and colleagues (2017) give methods with a **region of practical equivalence**.

::: challenge
Take a published comparison of two heuristics whose code is public. Repeat it with 10 seeds, on the original instances and on 30 new ones. Write a two-page report with a performance profile, a paired test and a confidence interval. If the result cannot be repeated, write politely to the authors.
:::

::: quiz
Q: Two methods ran on the same 30 instances with 5 seeds each. How many independent observations do you have?
+ 30
- 150
- 300
! Seeds on the same instance are not independent instances.
Q: Which summary is right for running times?
- The ordinary mean
+ The shifted geometric mean, with the number of unsolved cases
- The fastest run
! A single long run would dominate the ordinary mean.
Q: What does an ablation study show?
- That the method is optimal
+ How much each part of the method contributes
- The size of the instances
! Switch off one part at a time.
:::

::: try
1. Make a performance profile for the clustered instances only (even numbers) and one for the uniform ones.
2. In the "useless ideas" experiment, apply the Holm correction. How often do you now find a false success?
3. Draw a tornado chart for the network design model of Chapter 24.
:::

::: answer
```python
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
```
:::

::: papers
- E. D. Dolan and J. J. Moré (2002), [*Benchmarking optimization software with performance profiles*](https://arxiv.org/abs/cs/0102001), Mathematical Programming 91.
- J. N. Hooker (1995), *Testing heuristics: We have it all wrong*, Journal of Heuristics 1. Still true.
- J. Demšar (2006), *Statistical Comparisons of Classifiers over Multiple Data Sets*, Journal of Machine Learning Research 7.
- T. Koch, T. Berthold, J. Pedersen and C. Vanaret (2022), *Progress in mathematical programming solvers from 2001 to 2020*, EURO Journal on Computational Optimization 10.
:::
