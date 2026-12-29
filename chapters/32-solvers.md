---
title: Solvers, Speed, GPUs and Quantum Computers
part: 5
time: 60 min
lead: The same model can need a second or a week. This chapter shows how to choose and feed a solver, writes a modern LP method in twenty lines, and looks soberly at new hardware.
goals: Choose a solver; Avoid numerical trouble; Write PDLP and understand why GPUs like it; Judge quantum claims
---
## Which solver?

| Solver | Good for | Licence |
|---|---|---|
| **HiGHS** | LP, MILP, convex QP | open (MIT) |
| **SCIP** | MILP, MINLP, constraint handlers | open (Apache 2.0) |
| **OR-Tools CP-SAT** | scheduling, logic, whole numbers | open |
| **Clarabel, SCS, ECOS** | cones | open |
| **Ipopt** | smooth nonlinear, local | open |
| **Gurobi, CPLEX, COPT, Xpress** | large MILP, MIQP | commercial, usually free for universities |
| **cuPDLPx, cuOpt** | very large LPs on a GPU | open |

For a paper, an open solver has one great advantage: everybody can repeat your experiment. For very hard MILPs, the commercial solvers are still clearly faster. Hans Mittelmann publishes independent comparisons regularly.

::: tip Free licences
If you have a university email address, you can usually get a free academic licence for Gurobi, CPLEX or COPT. Keep your model code independent, for example with Pyomo or cvxpy, so that you can change the solver with one word.
:::

## Numbers that make a solver sick

Computers calculate with about 16 digits. If a model contains $0.0001$ and $10^9$ in the same row, nothing is safe. Solvers accept small errors, usually $10^{-6}$. With a big M of $10^7$, a "zero" of $10^{-6}$ allows a flow of 10.

```python
import numpy as np

def accepted(x, y, M, tol=1e-6):
    """The checks of a solver: is y nearly whole, and is x <= M * y nearly true?"""
    return abs(y - round(y)) <= tol and x - M * y <= tol

for M in (1e2, 1e5, 1e7):
    y = 1e-6
    x = M * y
    print(
        f"M = {M:7.0e}: switch y = {y} (rounds to 'off'), flow x = {x:8.4f}, accepted: {accepted(x, y, M)}"
    )
```

::: key Healthy models
- Choose units so that most numbers lie between 0.01 and 10,000: thousands of tonnes, not grams.
- Make every M as small as the data allow, or use indicator constraints.
- After solving, calculate the cost and all rules again with your own code.
- Do not ask for a gap of $10^{-9}$ if your demand forecast is wrong by 20%.
:::

## Speed without magic

The order of measures from Chapter 6 still holds: formulation, removal, start plan, gap, settings. Here is what a **strong link** (Chapter 5) and fewer **variables** can do.

```python
import time
import highspy

def cfl(n=70, m=40, seed=0):
    r = np.random.default_rng(seed)
    A, B = r.uniform(0, 100, (n, 2)), r.uniform(0, 100, (m, 2))
    return (
        np.linalg.norm(A[:, None] - B[None], axis=2),
        r.integers(5, 35, n).astype(float),
        r.integers(90, 200, m).astype(float),
        r.uniform(700, 1500, m).round(),
    )

def build(I, near=None, strong=True, seconds=60.0, gap=1e-3):
    c, d, cap, f = I
    n, m = c.shape
    h = highspy.Highs()
    h.silent()
    [
        h.setOptionValue(k, v)
        for k, v in (("time_limit", seconds), ("mip_rel_gap", gap))
    ]
    J = [np.argsort(c[i])[: near or m] for i in range(n)]
    y = h.addBinaries(m)
    x = {
        (i, int(j)): h.addVariable(lb=0, ub=1) for i in range(n) for j in J[i]
    }
    for i in range(n):
        h.addConstr(h.qsum(x[i, int(j)] for j in J[i]) == 1)
    for j in range(m):
        h.addConstr(
            h.qsum(d[i] * v for (i, k), v in x.items() if k == j)
            <= cap[j] * y[j]
        )
    if strong:
        [h.addConstr(1 * v <= y[j]) for (i, j), v in x.items()]
    t = time.perf_counter()
    h.minimize(
        h.qsum(f[j] * y[j] for j in range(m))
        + h.qsum(d[i] * c[i, j] * v for (i, j), v in x.items())
    )
    return (
        h.getObjectiveValue(),
        time.perf_counter() - t,
        h.getInfo().mip_node_count,
        len(x),
    )

res = {
    k: [build(cfl(seed=s), **kw) for s in range(4)]
    for k, kw in {
        "weak link": {"strong": False},
        "strong link": {},
        "strong link, 12 nearest sites": {"near": 12},
    }.items()
}
ref = np.array([min(r[s][0] for r in res.values()) for s in range(4)])
for k, r in res.items():
    r = np.array(r)
    print(
        f"{k:32} {r[0, 3]:5.0f} flow variables   nodes {r[:, 2].mean():6.0f}   cost against the best {np.mean(r[:, 0] / ref - 1):+.2%}"
    )
t = {k: np.exp(np.mean(np.log([q[1] for q in r]))) for k, r in res.items()}
slow = max(t.values())
print(
    "relative speed (this computer):",
    {k: f"{slow / v:.1f}x" for k, v in t.items()},
)
```

Cutting out far-away sites is a **heuristic** reduction, unless you prove it safe (for example with reduced costs, Chapter 4). Say so in the paper.

**Tuning** the settings with tools such as SMAC or irace can bring another factor of two or more, for one family of instances. Use separate instances for tuning and for the final report.

## A modern LP solver in twenty lines

For seventy years, LPs were solved with simplex and interior points. Both must solve large systems of equations, which is hard to do in parallel. A **first-order** method needs only multiplications of the matrix with a vector. GPUs love this.

The basis is the **primal-dual hybrid gradient** (Chambolle and Pock, 2011) for $\min\{c^\top x : Ax \ge b, x \ge 0\}$:

$$x^{k+1} = [x^k - \tau(c - A^\top y^k)]_+, \qquad y^{k+1} = [y^k + \sigma(b - A(2x^{k+1} - x^k))]_+$$

In words: the plan moves against its reduced costs, and the prices rise where a rule is broken. Applegate and colleagues (2021) added **averaging, restarts and scaling**, and made it a serious solver: **PDLP**.

```python cap="Restarts turn a slow approach into a straight fall"
import matplotlib.pyplot as plt

def pdlp(c, A, b, mode="restart", iters=20_000, tol=1e-7):
    m, n = A.shape
    v = np.random.default_rng(0).standard_normal(n)
    for _ in range(50):
        v = A.T @ (A @ v)
        v /= np.linalg.norm(v)  # power method: the largest stretch of A
    step, w = 0.95 / np.linalg.norm(A @ v), np.linalg.norm(
        c
    ) / np.linalg.norm(b)
    x, y = np.zeros(n), np.zeros(m)
    x0, y0, xs, ys, count, last, hist = x, y, 0 * x, 0 * y, 0, np.inf, []

    def error(x, y):
        return max(
            np.linalg.norm(np.maximum(b - A @ x, 0))
            / (1 + np.linalg.norm(b)),
            np.linalg.norm(np.maximum(A.T @ y - c, 0))
            / (1 + np.linalg.norm(c)),
            abs(c @ x - b @ y) / (1 + abs(c @ x) + abs(b @ y)),
        )

    for k in range(1, iters + 1):
        new = np.maximum(0, x - step / w * (c - A.T @ y))
        y = np.maximum(0, y + step * w * (b - A @ (2 * new - x)))
        x = new
        xs += x
        ys += y
        count += 1
        if k % 50:
            continue
        avg, cur = error(xs / count, ys / count), error(x, y)
        e = {"average": avg, "last": cur, "restart": min(avg, cur)}[mode]
        hist.append(e)
        if mode == "restart" and (
            e < 0.36 * last or count > 0.36 * k
        ):  # good progress, or waiting too long: begin again from the better point
            if avg < cur:
                x, y = xs / count, ys / count
            dx, dy = np.linalg.norm(x - x0), np.linalg.norm(y - y0)
            w = (
                np.sqrt(w * dy / dx) if min(dx, dy) > 1e-9 else w
            )  # balance plan and prices
            x0, y0, xs, ys, count, last = x, y, 0 * x, 0 * y, 0, e
        if e < tol:
            break
    return x, hist

r = np.random.default_rng(1)
r.uniform(0, 1, (120, 200))
n, m = 15, 25
C, d, s_ = (
    r.uniform(1, 10, (n, m)),
    r.uniform(1, 5, m),
    r.uniform(0.8, 1.6, n),
)
s_ = s_ / s_.sum() * d.sum() * 1.15  # a transport problem
A, b, c = (
    np.vstack(
        [np.kron(np.ones(n), np.eye(m)), -np.kron(np.eye(n), np.ones(m))]
    ),
    np.r_[d, -s_],
    C.ravel(),
)
from scipy.optimize import linprog

exact = linprog(c, A_ub=-A, b_ub=-b).fun
for mode, name in (
    ("average", "average of all steps"),
    ("last", "last step"),
    ("restart", "average with restarts"),
):
    x, h_ = pdlp(c, A, b, mode)
    plt.semilogy(50 * np.arange(1, len(h_) + 1), h_, label=name)
    print(
        f"{name:22}: {50 * len(h_):6} steps, error {h_[-1]:.0e}, cost {c @ x:.6f}  (HiGHS {exact:.6f})"
    )
plt.xlabel("Steps")
plt.ylabel("Largest relative error")
plt.legend()
plt.show()
```

## GPUs: what changed

Since about 2023, GPU versions of this method (cuPDLP, cuPDLPx, NVIDIA's cuOpt) solve some very large LPs much faster than classical solvers. Lu and Yang (2025) give an overview. The present picture:

- **Strong** for LPs with millions of variables, when moderate accuracy is enough.
- **Weak** for small problems (copying the data costs more than the calculation) and for very high accuracy.
- The answer is not a corner. For branch and bound one needs a **crossover** step, which is slow and sequential.
- For MILP, GPUs help today mainly with heuristics that find good plans quickly.

Interior-point methods on GPUs, and presolve on GPUs, are advancing at the same time. This field moves every few months, so read the newest benchmarks and not this paragraph.

## Going deeper: quantum computers without the noise

Quantum annealers and gate-model algorithms such as QAOA attack problems in the form of a **QUBO**: quadratic, unconstrained, binary.

$$\min_{x \in \{0, 1\}^n} x^\top Q x$$

Constraints must go into the objective as penalties. This is always possible, and it is the first problem: a knapsack constraint needs additional bits, and the penalties hide the real costs. Here is a small assignment problem as a QUBO, solved with a classical annealer.

```python
r = np.random.default_rng(2)
n = 7
C = r.integers(10, 60, (n, n)).astype(float)
from scipy.optimize import linear_sum_assignment

def qubo(C, pen):
    n = len(C)
    Q = np.zeros((n * n, n * n))
    idx = lambda i, j: i * n + j
    for i in range(n):
        for j in range(n):
            Q[idx(i, j), idx(i, j)] += C[i, j] - 2 * pen
            for k in range(n):
                if k != j:
                    Q[idx(i, j), idx(i, k)] += pen
                if k != i:
                    Q[idx(i, j), idx(k, j)] += pen
    return Q

def anneal(Q, sweeps, seed, T0, T1=1.0):
    r = np.random.default_rng(seed)
    N = len(Q)
    x = r.integers(0, 2, N)
    g = 2 * Q @ x - 2 * np.diag(Q) * x + np.diag(Q)
    for s in range(sweeps):
        T = T0 * (T1 / T0) ** (s / sweeps)
        u = r.random(N)
        for i in r.permutation(N):
            d = (1 - 2 * x[i]) * g[i]
            if d < 0 or u[i] < np.exp(-d / T):
                x[i] ^= 1
                g += 2 * Q[i] * (2 * x[i] - 1)
                g[i] -= 2 * Q[i, i] * (2 * x[i] - 1)
    return x.reshape(n, n)

i, j = linear_sum_assignment(C)
opt = C[i, j].sum()
print(
    f"49 binary variables, exact optimum {opt:.0f} (found in microseconds by the Hungarian method)"
)
for pen in (15, 60, 400):
    X = [anneal(qubo(C, pen), 150, s, pen) for s in range(30)]
    ok = [x for x in X if (x.sum(0) == 1).all() and (x.sum(1) == 1).all()]
    print(
        f"penalty {pen:3}: valid plans {len(ok) / 30:4.0%}, mean cost of the valid ones {np.mean([(C * x).sum() for x in ok]) if ok else float('nan'):.0f}"
    )
```

With a small penalty, the rules are broken. With a large one, the costs disappear behind it. The same happens on quantum hardware, plus noise and few connections between the qubits.

**The honest state.** For combinatorial optimisation, no broadly accepted practical advantage of quantum computers over the best classical solvers has been shown so far. Theory suggests at most a quadratic gain for general search (Grover), and this needs large, error-corrected machines. Claims of success often compare with a weak classical method, or with special problems made for the hardware. It is a fair research field, if you ask the right question: compare with **the best** classical method, count the complete time, and publish the instances.

::: challenge
Take ten LP relaxations from your own work or from MIPLIB. Compare HiGHS simplex, HiGHS interior point (with and without crossover) and PDLP at tolerances $10^{-4}$ and $10^{-8}$. Make a performance profile (Chapter 34). For which shape of problem does each one win?
:::

::: quiz
Q: Why do GPUs suit PDLP better than the simplex method?
+ It needs only matrix-vector products, which run in parallel
- It needs less memory for the matrix
- It gives corner solutions
! Simplex steps depend on each other and are hard to run in parallel.
Q: A model contains M = 10,000,000. What can happen?
- The solver refuses it
+ A switch that is "nearly zero" lets real amounts through
- Nothing, large numbers are safe
! Tolerance times M is a real quantity.
Q: What must a fair quantum study contain?
- A larger number of qubits
+ A comparison with the best classical method on the same instances
- A new metaphor
! Many announced advantages disappear with a stronger baseline.
:::

::: try
1. In `pdlp`, start with a weight `w` that is 100 times larger, once with and once without the balancing line. How many steps are needed now?
2. Change the units in `cfl`: demand in kilograms in place of tonnes, costs unchanged per tonne. Does HiGHS still solve it well?
3. Look up the newest results of Hans Mittelmann's benchmarks. Which open solver leads for MILP?
:::

::: answer
```python
for sites in (4, 8, 16, 40):
    r_ = [build(cfl(seed=s), near=sites) for s in range(4)]
    print(
        f"{sites:2} nearest sites: cost {np.mean([a[0] / b for a, b in zip(r_, ref)]) - 1:+.2%} against the best known, {r_[0][3]} flow variables"
    )
```
This extra experiment shows how far you may cut: with too few sites, the cost rises.
:::

::: papers
- D. Applegate et al. (2021), [*Practical Large-Scale Linear Programming using Primal-Dual Hybrid Gradient*](https://arxiv.org/abs/2106.04756), NeurIPS.
- H. Lu and J. Yang (2025), [*An Overview of GPU-based First-Order Methods for Linear Programming and Extensions*](https://arxiv.org/abs/2506.02174).
- H. Lu, Z. Peng and J. Yang (2025), [*cuPDLPx*](https://arxiv.org/abs/2507.14051).
- Q. Huangfu and J. A. J. Hall (2018), [*Parallelizing the dual revised simplex method*](https://arxiv.org/abs/1503.01889), Mathematical Programming Computation 10. The basis of HiGHS.
:::
