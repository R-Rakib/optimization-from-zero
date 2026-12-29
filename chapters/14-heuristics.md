---
title: Heuristics and Metaheuristics
part: 3
time: 70 min
lead: When a problem is too large for a proof, we search cleverly and accept a very good plan. Nature, metal and memory have inspired methods. A few of them deserve your trust.
goals: Build greedy and local search methods; Escape from local optima with annealing and tabu search; Write a genetic algorithm and an ALNS; Compare them fairly with exact methods
---
## Good enough, soon enough

A **heuristic** is a rule that usually finds a good plan and promises nothing. A **metaheuristic** is a general recipe for building one. You need them when the instance is huge, when the answer must come in seconds, or when the objective is a black box such as a simulation.

Our test problem is the travelling salesman with 60 cities. We compute the optimum with the exact method of Chapter 9, so we can measure every heuristic honestly.

```python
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
```

## Build, then improve

```python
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
```

2-opt stops at a **local optimum**. No single move helps any more, but a better tour exists. All metaheuristics are answers to one question: how do we get out of here?

## Simulated annealing: accept a bad step now and then

Metal that cools slowly forms perfect crystals. In 1983 Kirkpatrick, Gelatt and Vecchi used the same idea for optimisation. A worse plan is accepted with probability $e^{-\Delta/T}$. When the **temperature** $T$ is high, almost everything is accepted. When it is low, only improvements are.

{{w:sa}}

::: story Shaking a box of rice
You want to fit more rice into a box. First you shake strongly, then more and more gently. Shaking makes things worse for a moment. But without it, the empty spaces inside would stay forever.
:::

```python cap="The current tour jumps around while it is hot, and settles as it cools"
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
```

The two numbers that matter are the starting temperature (so that about half of the bad moves are accepted) and the number of steps.

## Tabu search: do not go back

Fred Glover's **tabu search** (1986) always takes the best move, even if it makes the plan worse. To avoid walking in circles, it keeps a short memory: what was just changed must not be changed back for a while. An exception, the **aspiration** rule, allows a forbidden move if it gives a new record.

```python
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
```

## Genetic algorithms: mix good plans

A **population** of plans lives together. Good ones are chosen as parents. A **crossover** mixes two parents, a **mutation** changes a detail, and the best survive. For tours, we need a crossover that produces valid tours, such as the **order crossover**: copy a part of one parent, and fill the rest in the order of the other.

```python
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
```

The pure genetic algorithm is weak here. Together with local search it is excellent. This is a general result: the best evolutionary methods for routing, such as HGS, are **hybrids**.

## ALNS: destroy and repair

**Large neighbourhood search** (Shaw, 1998) takes a plan, removes a part of it, and rebuilds it well. The **adaptive** version of Ropke and Pisinger (2006) has several ways to destroy and repair, and learns while running which ones work. It is a favourite for rich, realistic problems, because each new rule only touches the repair step.

```python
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
```

## A fair comparison

One run of a random method says nothing. Give each method the same time, use several seeds, and show the spread.

```python cap="Ten runs of each method. The line is the optimum"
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
```

## The zoo of metaphors

Every year brings new algorithms named after wolves, whales, bats, or black holes. Kenneth Sörensen (2015) called the metaphor a cover that hides old ideas. Several journals now reject "novel" metaphor methods without real new content. The rule is simple:

::: key A test for any metaheuristic
Remove the animal from the description. What does the method do that annealing, tabu search, evolution or ALNS does not? If the answer is "nothing", use the classic method and cite it. Your contribution should be in the **problem**, the **neighbourhood**, or the **analysis**.
:::

## Matheuristics: the best of both worlds

A **matheuristic** uses a MILP solver inside a heuristic. Popular recipes:

- **Fix and optimise:** freeze most of the plan, optimise a window exactly, and move the window.
- **Relax and fix:** make the first weeks whole, keep the later weeks fractional, and roll forward.
- **Local branching** (Fischetti and Lodi, 2003): "find the best plan that differs from the current one in at most 20 decisions".
- **Kernel search:** solve only with the promising variables, then add others in small groups.

For supply chain models with hundreds of thousands of binaries, these are often the most practical choice.

## Going deeper: a matheuristic with a guarantee

We take a capacitated location problem with 500 customers and 150 possible sites, and try **kernel search** (Angelelli, Mansini and Speranza, 2010). The idea fits into three steps.

1. Solve the relaxation. It takes a second.
2. The sites that the relaxation uses at least partly form the **kernel**. Forget the others for now.
3. Solve the MILP on the kernel only.

```python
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
```

Read both rows. In a short time the kernel wins clearly. With more time, the whole model catches up, because HiGHS is a strong solver. This is the honest picture of matheuristics: their advantage is **speed**, and it grows with the size. Notice also that the LP relaxation gives a **bound**. So this heuristic comes with a guarantee.

**No free lunch.** Wolpert and Macready (1997) proved that, averaged over all thinkable problems, every search method is equally good. The practical meaning: a method is good **because it fits the structure** of a problem. Spend your time on a clever neighbourhood, not on tuning the fifth parameter.

**Tuning without cheating.** Tune the parameters on one set of instances (with a tool such as irace or Optuna) and report the results on **another**. Otherwise you measure how well you memorised the test.

**Hyper-heuristics and AI.** Newer research lets machine learning choose the operators, or lets a language model write new ones. Google DeepMind's FunSearch (2023) and its followers found new heuristics for bin packing in this way. Chapters 30 and 31 continue here.

::: challenge
Write an ALNS for the vehicle routing problem of Chapter 9 with three destroy and two repair operators (greedy and regret-2). Then do an **ablation study**: switch off one operator at a time, 10 seeds each. Which one really matters?
:::

::: quiz
Q: At a high temperature, simulated annealing ...
- accepts only improvements
+ accepts many worse plans
- stops the search
! This is what allows it to leave local optima.
Q: What does the tabu list do?
+ It forbids undoing recent changes for a while
- It stores the best plans
- It removes bad variables from the model
! A short memory prevents walking in circles.
Q: A paper presents one run of a new method that beats one run of an old one. What is missing?
- A better animal name
+ Several seeds, equal time, and a measure of spread
- A larger population
! Random methods must be compared as distributions.
:::

::: try
1. Run `anneal` with 10,000, 50,000 and 400,000 steps. Draw the gap against the steps.
2. In ALNS, remove the adaptive weights (keep all equal). Does it get worse?
3. Write an *iterated local search*: 2-opt, then a random double-bridge kick, then 2-opt again.
:::

::: answer
```python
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
```
Iterated local search is one of the simplest metaheuristics, and one of the best for its size.
:::

::: papers
- S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi (1983), *Optimization by Simulated Annealing*, Science 220.
- S. Ropke and D. Pisinger (2006), *An Adaptive Large Neighborhood Search Heuristic for the Pickup and Delivery Problem with Time Windows*, Transportation Science 40(4).
- K. Sörensen (2015), *Metaheuristics: the metaphor exposed*, International Transactions in Operational Research 22(1).
- Book: M. Gendreau and J.-Y. Potvin (editors), *Handbook of Metaheuristics*, 3rd edition (Springer, 2019).
:::
