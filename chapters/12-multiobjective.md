---
title: Many Goals at Once
part: 3
time: 65 min
lead: Cheap, green, fair, fast. Real decisions never have one goal. Multi-objective optimisation does not hide the conflict. It draws a map of it.
goals: Understand Pareto optimality; See why weighted sums miss solutions; Write a correct epsilon-constraint method; Use NSGA-II and compare fronts honestly
---
## What does "best" mean now?

You buy a phone. One is cheaper, another has a better camera. Neither is "better". But a phone that is more expensive **and** has a worse camera is out of the race. We say it is **dominated**.

A plan is **Pareto optimal** (or efficient) if no other plan is at least as good in all goals and better in one. All these plans together form the **Pareto front**.

{{w:pareto}}

::: key What the analyst does, and what the manager does
The analyst finds the front. The manager chooses a point on it. An analyst who quietly multiplies emissions by 0.3 and reports a single "optimal" plan has made a political decision and hidden it in a number.
:::

## A running example

A company chooses warehouses and trucks. Diesel trucks are cheap. Electric trucks are clean. Some sites are cheap to open, but far away. Goal 1 is cost, and goal 2 is emissions.

```python
import highspy
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(12)
n, m = 16, 6
C_, S_ = rng.uniform(0, 100, (n, 2)), rng.uniform(5, 95, (m, 2))
D = np.linalg.norm(C_[:, None] - S_[None], axis=2)
dem = rng.integers(5, 25, n).astype(float)
fix = rng.uniform(1500, 4500, m).round()
price, dirt = np.array([0.9, 1.7]), np.array(
    [1.0, 0.25]
)  # diesel, electric: per tonne and km

class Net:
    def __init__(self, seconds=30):
        h = self.h = highspy.Highs()
        h.silent()
        h.setOptionValue("time_limit", float(seconds))
        h.setOptionValue("mip_rel_gap", 1e-7)
        y, x = h.addBinaries(m), h.addBinaries(
            [(i, j, k) for i in range(n) for j in range(m) for k in range(2)]
        )
        for i in range(n):
            h.addConstr(
                h.qsum(x[i, j, k] for j in range(m) for k in range(2)) == 1
            )
            [h.addConstr(x[i, j, 0] + x[i, j, 1] <= y[j]) for j in range(m)]
        self.cost = h.qsum(fix[j] * y[j] for j in range(m)) + h.qsum(
            price[k] * dem[i] * D[i, j] * v for (i, j, k), v in x.items()
        )
        self.co2 = h.qsum(0.2 * fix[j] * y[j] for j in range(m)) + h.qsum(
            dirt[k] * dem[i] * D[i, j] * v for (i, j, k), v in x.items()
        )
        self.y, self.x = y, x

    def value(self, e):
        return float(self.h.val(e))

    def solve(self, objective):
        self.h.minimize(objective)
        return self.value(self.cost), self.value(self.co2)

a, b = Net(), Net()
cheap, clean = a.solve(1 * a.cost), b.solve(1 * b.co2)
print("cheapest plan:  cost %.0f, emissions %.0f" % cheap)
print("cleanest plan:  cost %.0f, emissions %.0f" % clean)
```

::: lines
x[i, j, k] || Customer i is served from site j by a truck of type k.
.2 * fix[j] || Building a site also causes emissions.
mip_rel_gap 1e-7 || For a front we need precise optima. With a loose gap, points get mixed up.
:::

## Way 1: weighted sum

Minimise $w \cdot \text{cost} + (1 - w)\cdot\text{emissions}$ for many values of $w$. It is easy and popular, and it has a serious defect. It finds only points that a straight line can touch from below. Points in a dent of the front are Pareto optimal, and **no weight** will ever find them.

```python
def weighted(k=41):
    out = set()
    s = (clean[0] - cheap[0]), (cheap[1] - clean[1])
    for w in np.linspace(0.001, 0.999, k):
        N = Net()
        c, e = N.solve((w / s[0]) * N.cost + ((1 - w) / s[1]) * N.co2)
        out.add((round(c, 1), round(e, 1)))
    return sorted(out)

W = weighted()
print(len(W), "different points from 41 weights")
```

Notice something else. Many different weights gave the same point. Evenly spread weights do not give evenly spread plans.

## Way 2: the ε-constraint method

Keep one goal in the objective, and turn the other into a rule: minimise cost subject to emissions $\le \varepsilon$. Then lower $\varepsilon$ step by step. This finds every kind of Pareto point, including those in the dents.

One detail is often wrong in papers. If two plans have the same cost, the solver may return the one with higher emissions, which is dominated. Such a point is only **weakly** efficient. **AUGMECON** (Mavrotas, 2009) repairs this by giving a tiny reward for slack:

$$\min\; \text{cost} - \delta \cdot \frac{s}{\text{range}} \qquad \text{s.t.}\quad \text{emissions} + s = \varepsilon,\; s \ge 0$$

```python cap="The weighted sum finds only the outer corners. The epsilon-constraint method finds the whole front"
def epsilon_front(points=40):
    out, seen = [], set()
    rng_ = cheap[1] - clean[1]
    for eps in np.linspace(cheap[1], clean[1], points):
        N = Net()
        s = N.h.addVariable(lb=0)
        N.h.addConstr(N.co2 + s == float(eps) + 1e-6)
        c, e = N.solve(N.cost - (0.5 / rng_) * s)
        if (round(c, 1), round(e, 1)) not in seen:
            seen.add((round(c, 1), round(e, 1)))
            out.append((c, e))
    return np.array(out)

F = epsilon_front()
Wn = np.array(W)
plt.plot(F[:, 0], F[:, 1], "o", ms=5, label=f"epsilon-constraint ({len(F)})")
plt.plot(
    Wn[:, 0], Wn[:, 1], "x", ms=9, mew=2, label=f"weighted sum ({len(W)})"
)
plt.xlabel("Cost")
plt.ylabel("Emissions")
plt.legend()
plt.show()
k = np.argmax(
    [
        (F[0, 1] - e) / (F[0, 1] - F[-1, 1])
        - (c - F[0, 0]) / (F[-1, 0] - F[0, 0])
        for c, e in F
    ]
)
print(
    f"a good compromise: +{F[k, 0] / F[0, 0] - 1:.0%} cost for {1 - F[k, 1] / F[0, 1]:.0%} less emissions"
)
```

This last line is the sentence that a manager remembers. Fronts often have a **knee**: the first savings are cheap, and the last ones are terribly expensive.

::: warn The payoff table
To choose the range of $\varepsilon$ you need the best and the worst value of each goal on the front. With two goals, solve **lexicographically**: first the best cost, then, among all plans with this cost, the best emissions. With three or more goals, the worst values ("nadir point") are difficult to find, and the simple table is only an estimate. Say so in your paper.
:::

## Way 3: goal programming

Sometimes there are targets: "cost about 20 million, emissions below 900 tonnes, at least 50 jobs". Charnes and Cooper (1961) minimise the distances from the targets. It is quick and easy to explain. The danger: if a target is too modest, the method stops at a plan that could be improved for free. Check the result by one more run that improves all goals.

## Way 4: evolutionary algorithms

For black-box or strongly nonlinear problems, a population of plans can approach the whole front in one run. **NSGA-II** (Deb and colleagues, 2002) is the classic: it sorts plans into layers of dominance and prefers lonely points, so that the front is spread out.

```python cap="NSGA-II against the exact front"
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize as evolve

class Design(
    Problem
):  # genes: which sites are open, and one switch per customer: diesel or electric
    def __init__(self):
        super().__init__(n_var=m + n, n_obj=2, xl=0, xu=1, vtype=bool)

    def _evaluate(self, X, out, *a, **k):
        F_ = []
        for g in X.astype(bool):
            o = np.where(g[:m])[0]
            if len(o) == 0:
                F_.append([1e6, 1e6])
                continue
            t = dem * D[:, o].min(1)
            e = g[m:].astype(int)
            F_.append(
                [
                    fix[o].sum() + (price[e] * t).sum(),
                    0.2 * fix[o].sum() + (dirt[e] * t).sum(),
                ]
            )
        out["F"] = np.array(F_)

res = evolve(
    Design(),
    NSGA2(
        pop_size=80,
        sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(),
        mutation=BitflipMutation(),
        eliminate_duplicates=True,
    ),
    ("n_gen", 120),
    seed=1,
)
G = res.F[np.argsort(res.F[:, 0])]
plt.plot(F[:, 0], F[:, 1], "o", ms=5, label="exact")
plt.plot(G[:, 0], G[:, 1], ".", ms=6, label="NSGA-II")
plt.xlabel("Cost")
plt.ylabel("Emissions")
plt.legend()
plt.show()
print(
    "best cost   exact %.0f   NSGA-II %.0f" % (F[:, 0].min(), G[:, 0].min())
)
print(
    "best CO2    exact %.0f   NSGA-II %.0f" % (F[:, 1].min(), G[:, 1].min()),
    "   points found:",
    len(G),
)
```

On this small problem the evolutionary method works well, and it returns many points in one run. But it gives **no proof**. When an exact method is possible, use it at least on small instances to check the heuristic.

For more than three goals, dominance loses its power, because almost every plan is best in something. Use NSGA-III or MOEA/D, or better, ask whether all these goals are truly different.

## Comparing two fronts

You cannot compare fronts by looking at a picture. The standard measure is the **hypervolume**: the size of the area that the front dominates, up to a reference point. Larger is better.

```python
def hypervolume(P, ref):
    P = np.array(
        sorted(p for p in map(tuple, P) if p[0] < ref[0] and p[1] < ref[1])
    )
    v, y = 0.0, ref[1]
    for c, e in P:
        if e < y:
            v += (ref[0] - c) * (y - e)
            y = e
    return v

lo, hi = F.min(0), F.max(0)
norm = lambda P: (np.asarray(P) - lo) / (hi - lo)
for name, P in [
    ("epsilon-constraint", F),
    ("weighted sum", Wn),
    ("NSGA-II", G),
]:
    print(
        f"{name:20} hypervolume {hypervolume(norm(P), (1.1, 1.1)):.4f}   points {len(P)}"
    )
```

Always scale the goals first, use the same reference point for all methods, and report several runs for random methods.

## Going deeper: three goals, and the exact set

**Finding every point.** With integer data, the ε-method can find **all** Pareto points: after each solution with emissions $e$, demand emissions $\le e - 1$. The number of solved models equals the number of points plus one.

**Three goals.** Now we need a grid over two of them. Many grid cells are empty or give the same point. AUGMECON2 jumps over cells using the slack: if the solution is much cleaner than required, the next cells would give the same plan. Newer methods, such as the L-shape and box-splitting methods of Kirlik and Sayın (2014), search only regions that can still contain something new.

**Is the front convex?** Points that a weighted sum can find are called **supported**. The others are **unsupported**. In integer problems, most points are unsupported, and their share grows with the size. This is the exact reason why a weighted sum is a poor choice for MILP models. Let us count.

```python
from itertools import product as cross

r = np.random.default_rng(2)
items = 16
v1, wt = r.integers(10, 60, items), r.integers(10, 60, items)
v2 = 70 - v1 + r.integers(-8, 9, items)
X = np.array(list(cross((0, 1), repeat=items)))
X = X[X @ wt <= wt.sum() // 2]
O = np.unique(np.c_[X @ v1, X @ v2], axis=0)[::-1]
front, top = [], -1
for (
    p
) in (
    O
):  # falling first goal: keep a point when the second goal reaches a new record
    if p[1] > top:
        front.append(tuple(int(t) for t in p))
        top = p[1]
sup = {
    max(front, key=lambda p: w * p[0] + (1 - w) * p[1])
    for w in np.linspace(0, 1, 20_001)
}
print(
    "Pareto points:",
    len(front),
    "   found by 20,001 weights:",
    len(sup),
    "   missed:",
    len(front) - len(sup),
)
```

**Uncertainty and many goals.** In a model with scenarios you can treat **expected cost** and **risk** as two goals (Chapter 18). Cost, emissions and resilience under uncertainty is a common setting of present research. The weak point of many such papers is not the model. It is the comparison: no hypervolume, no exact check, and no word on how a manager should choose.

**Choosing a point.** After the front comes a decision. The next chapter shows the usual tools: TOPSIS, VIKOR and AHP. Interactive methods, in which the manager looks at a point and says "less of this, more of that", are older, honest, and still too rare.

::: challenge
Add a third goal to `Net`: the largest distance of any customer (fairness). Write an ε-constraint grid with 8 × 8 cells and the jump rule of AUGMECON2. Count the solved models with and without the jump.
:::

::: quiz
Q: Plan A costs 10 and emits 5. Plan B costs 12 and emits 5. What is true?
- Both are Pareto optimal
+ B is dominated by A
- A is dominated by B
! A is equal in one goal and better in the other.
Q: Why can a weighted sum miss Pareto points in an integer problem?
+ Some points lie in a dent of the front
- The weights must be whole numbers
- The solver is not exact
! These points are called unsupported.
Q: Two methods give two fronts. What is a fair comparison?
- The one with more points wins
- Compare only the cheapest points
+ The hypervolume after scaling, with one reference point
! The hypervolume measures closeness and spread in one number.
:::

::: try
1. Reduce the price of electric transport from 1.7 to 1.2. How does the front move?
2. Run NSGA-II with 5 different seeds and report the mean and spread of the hypervolume.
3. Write a goal programme for the targets: cost 12,000 and emissions 5,000.
:::

::: answer
```python
hv = []
for s in range(5):
    q = evolve(
        Design(),
        NSGA2(
            pop_size=80,
            sampling=BinaryRandomSampling(),
            crossover=TwoPointCrossover(),
            mutation=BitflipMutation(),
            eliminate_duplicates=True,
        ),
        ("n_gen", 60),
        seed=s,
    )
    hv.append(hypervolume(norm(q.F), (1.1, 1.1)))
print(f"hypervolume {np.mean(hv):.4f} +/- {np.std(hv):.4f}")
N = Net()
u1, u2 = N.h.addVariable(lb=0), N.h.addVariable(lb=0)
N.h.addConstr(N.cost - u1 <= 12000)
N.h.addConstr(N.co2 - u2 <= 5000)
print(
    "goal programme: cost %.0f, emissions %.0f"
    % N.solve(u1 / 12000 + u2 / 5000)
)
```
:::

::: papers
- G. Mavrotas (2009), *Effective implementation of the ε-constraint method in Multi-Objective Mathematical Programming problems*, Applied Mathematics and Computation 213(2).
- K. Deb, A. Pratap, S. Agarwal and T. Meyarivan (2002), *A fast and elitist multiobjective genetic algorithm: NSGA-II*, IEEE Transactions on Evolutionary Computation 6(2).
- G. Kirlik and S. Sayın (2014), *A new algorithm for generating all nondominated solutions of multiobjective discrete optimization problems*, European Journal of Operational Research 232(3).
- Book: M. Ehrgott, *Multicriteria Optimization*, 2nd edition (Springer, 2005).
:::
