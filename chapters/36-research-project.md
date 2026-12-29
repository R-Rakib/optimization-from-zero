---
title: A Complete Research Project
part: 6
time: 90 min
lead: Now everything comes together. We go from a question to a model, from the model to results, and from the results to sentences that a journal could print. Take this chapter as the skeleton of your own study.
goals: Carry out a complete study in ten steps; Combine stochastic programming, two goals and resilience; Test the design on new futures; Turn numbers into insights
---
## Step 1: the question

**Decision:** where to build plants and collection centres, and how much backup capacity to reserve. **Difficulty:** demand, return rate and quality are uncertain, and a plant can fail. **Two goals:** expected cost and expected emissions. **Resilience:** the bad cases must stay bearable.

> *How much more does a closed-loop network cost if it must keep its service in the worst 10% of futures, and does this protection help or hurt the climate goal?*

The question can be answered with numbers, and before we begin we do not know the answer. Write down your own guess now.

::: story Before the journey
A captain who leaves the harbour without a guess about the weather learns nothing from the storm. Write your hypothesis on a piece of paper and put it into a drawer. Open it at the end of this chapter.
:::

## Step 2: assumptions

1. One product, one representative year. *Limit: no growth over time.*
2. Buildings and reserved capacity are decided first. Flows react to the scenario.
3. Returned goods are recycled into new material (share $\eta$ of the usable part) or thrown away.
4. A plant failure removes 70% of its yearly capacity. At most one plant fails in a year.
5. Backup capacity is bought from a contractor: a small fee for the reservation, and a high price when used. The contractor works with older, dirtier machines.
6. In a planned year without a failure, every customer must be served. Unserved demand is allowed only after a failure, at a high penalty.
7. All data are artificial, from a generator with a fixed seed. *So the numbers are not valid for any real company. The method is.*

## Step 3: the model

$$
\begin{aligned}
\min\ & \textstyle\sum_p f_pY_p + \sum_g h_gZ_g + rB + \sum_\omega \pi_\omega\,\text{Op}_\omega\\
\text{s.t. } & \textstyle\sum_p X_{pc\omega} + E_{c\omega} + U_{c\omega} = d_{c\omega} && \text{demand}\\
& \textstyle\sum_c X_{pc\omega} \le \text{cap}_p(1 - 0.7\,\phi_{p\omega})Y_p, \quad \sum_c E_{c\omega} \le B && \text{capacity, backup}\\
& \textstyle N_{p\omega} + \eta\sum_g R_{gp\omega} = \sum_c X_{pc\omega} && \text{material}\\
& \textstyle\sum_g C_{cg\omega} \le \rho_\omega d_{c\omega}, \quad \sum_c C_{cg\omega} \le \text{cap}_gZ_g, \quad \sum_p R_{gp\omega} \le q_\omega\sum_c C_{cg\omega} && \text{returns}\\
& \textstyle\sum_\omega \pi_\omega\,\text{CO2}_\omega \le \varepsilon && \text{second goal}\\
& \text{CVaR}_{90\%}(\text{unserved share}) \le \beta && \text{resilience}
\end{aligned}
$$

## Step 4: data and code

```python
import highspy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class Case:
    def __init__(self, seed=10, P=6, C=18, G=6):
        g = np.random.default_rng(seed)
        self.P, self.C, self.G = P, C, G
        self.plant, self.city, self.centre = (
            g.uniform(0, 300, (k, 2)) for k in (P, C, G)
        )
        ds = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=2)
        self.pc, self.cg, self.gp = (
            ds(self.plant, self.city),
            ds(self.city, self.centre),
            ds(self.centre, self.plant),
        )
        self.d = g.integers(40, 160, C).astype(float)
        self.capP, self.capG = g.integers(550, 950, P).astype(
            float
        ), g.integers(150, 320, G).astype(float)
        self.fP, self.fG = g.integers(9000, 15000, P).astype(
            float
        ), g.integers(900, 1800, G).astype(float)
        (
            self.new,
            self.make,
            self.km,
            self.collect,
            self.recycle,
            self.dump,
        ) = (30.0, 14.0, 0.045, 3.0, 6.0, 4.0)
        self.fee, self.use, self.lost = 16.0, 66.0, 130.0
        self.eta = 0.85
        self.co = dict(
            new=9.0, make=4.0, km=0.012, rec=2.5, dump=1.5, backup=19.0
        )

    def scenarios(self, n, seed):
        """Each scenario: demand, return rate, usable share, failed plant (or -1), all from one generator."""
        g = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            z = g.normal(0, 0.12)
            rho = float(np.clip(g.normal(0.42, 0.1), 0.1, 0.75))
            q = float(
                np.clip(
                    0.8 - 0.5 * (rho - 0.42) + g.normal(0, 0.05), 0.4, 0.95
                )
            )
            fail = int(g.integers(self.P)) if g.random() < 0.25 else -1
            out.append(
                (
                    np.maximum(
                        5, self.d * (1 + z + g.normal(0, 0.12, self.C))
                    ).round(1),
                    rho,
                    q,
                    fail,
                )
            )
        return out

def solve(
    D, S, eps=None, beta=None, fix=None, goal="cost", seconds=60.0, gap=2e-3
):
    P, C, G, n = range(D.P), range(D.C), range(D.G), len(S)
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", seconds)
    h.setOptionValue("mip_rel_gap", gap)
    q = h.qsum
    Y, Z, B = h.addBinaries(D.P), h.addBinaries(D.G), h.addVariable(lb=0)
    cost, co2, short = [], [], []
    if fix:
        [h.addConstr(1 * Y[p] == float(fix[0][p])) for p in P]
        [h.addConstr(1 * Z[g] == float(fix[1][g])) for g in G]
        h.addConstr(1 * B == float(fix[2]))
    for d, rho, use, fail in S:
        X, K, R = (
            h.addVariables(D.P, D.C, lb=0),
            h.addVariables(D.C, D.G, lb=0),
            h.addVariables(D.G, D.P, lb=0),
        )
        E, U, N = (
            h.addVariables(D.C, lb=0),
            h.addVariables(D.C, lb=0),
            h.addVariables(D.P, lb=0),
        )
        for c in C:
            h.addConstr(q(X[p, c] for p in P) + E[c] + U[c] == float(d[c]))
            h.addConstr(q(K[c, g] for g in G) <= float(rho * d[c]))
        if fail < 0 and fix is None:
            [
                h.addConstr(1 * U[c] == 0) for c in C
            ]  # in a year without failure, everyone is served
        for p in P:
            h.addConstr(
                q(X[p, c] for c in C)
                <= float(D.capP[p] * (0.3 if p == fail else 1)) * Y[p]
            )
            h.addConstr(
                N[p] + D.eta * q(R[g, p] for g in G) == q(X[p, c] for c in C)
            )
            [h.addConstr(1 * X[p, c] <= float(d[c]) * Y[p]) for c in C]
        for g in G:
            h.addConstr(q(K[c, g] for c in C) <= float(D.capG[g]) * Z[g])
            h.addConstr(q(R[g, p] for p in P) <= use * q(K[c, g] for c in C))
        h.addConstr(q(E[c] for c in C) <= 1 * B)
        made, back, rec, got, new = (
            q(X[p, c] for p in P for c in C),
            q(E[c] for c in C),
            q(R[g, p] for g in G for p in P),
            q(K[c, g] for c in C for g in G),
            q(N[p] for p in P),
        )
        way = (
            q(D.pc[p, c] * X[p, c] for p in P for c in C)
            + q(D.cg[c, g] * K[c, g] for c in C for g in G)
            + q(D.gp[g, p] * R[g, p] for g in G for p in P)
        )
        o = D.co
        cost.append(
            D.new * new
            + D.make * made
            + D.km * way
            + D.collect * got
            + D.recycle * rec
            + D.dump * (got - rec)
            + D.use * back
            + D.lost * q(U[c] for c in C)
        )
        co2.append(
            o["new"] * new
            + o["make"] * made
            + o["km"] * way
            + o["rec"] * rec
            + o["dump"] * (got - rec)
            + o["backup"] * back
        )
        short.append(q(U[c] for c in C) * (1 / float(d.sum())))
    first = (
        q(D.fP[p] * Y[p] for p in P)
        + q(D.fG[g] * Z[g] for g in G)
        + D.fee * B
    )
    total, clean = first + 1 / n * q(cost), 1 / n * q(co2)
    if eps is not None:
        h.addConstr(clean <= float(eps))
    if beta is not None:
        t, v = h.addVariable(lb=0), h.addVariables(n, lb=0)
        [h.addConstr(v[s] >= short[s] - t) for s in range(n)]
        h.addConstr(
            t + 1 / (0.1 * n) * q(v[s] for s in range(n)) <= float(beta)
        )  # the linear form of CVaR
    h.minimize(total if goal == "cost" else clean + 1e-4 * total)
    st = h.modelStatusToString(h.getModelStatus())
    if "nfeasible" in st:
        return None
    val = lambda e: float(h.val(e))
    sh = np.array([val(e) for e in short])
    k = max(1, round(0.1 * n))
    return {
        "cost": val(total),
        "co2": val(clean),
        "plants": [p for p in P if h.val(Y[p]) > 0.5],
        "centres": [g for g in G if h.val(Z[g]) > 0.5],
        "backup": val(1 * B),
        "service": 1 - sh.mean(),
        "worst10": np.sort(sh)[-k:].mean(),
        "design": (
            np.array([round(h.val(Y[p])) for p in P]),
            np.array([round(h.val(Z[g])) for g in G]),
            val(1 * B),
        ),
        "gap": h.getInfo().mip_gap,
    }

D = Case()
S = D.scenarios(30, 1)
show = (
    lambda r: f"cost {r['cost']:8.0f}   CO2 {r['co2']:7.0f}   plants {r['plants']}   centres {len(r['centres'])}   backup {r['backup']:4.0f}   service {r['service']:.2%}   worst 10% unserved {r['worst10']:.1%}"
)
base = solve(D, S)
print(show(base))
```

## Step 5: check before you believe

```python
one = [(D.d, 0.42, 0.8, -1)]
checks = {
    "tight resilience never cheaper": solve(D, S, beta=0.02)["cost"]
    >= base["cost"] * 0.997,
    "same design, same cost": abs(
        solve(D, S, fix=base["design"])["cost"] / base["cost"] - 1
    )
    < 3e-3,
    "no uncertainty is cheaper": solve(D, one)["cost"] < base["cost"],
    "cleanest plan is not dirtier": solve(D, S, goal="co2")["co2"]
    <= base["co2"] + 1,
}
for k, v in checks.items():
    print("ok  " if v else "FAIL", k)
```

## Step 6: was the stochastic model necessary?

```python
test = D.scenarios(200, 777)
designs = {
    "average future": solve(D, one),
    "30 scenarios": base,
    "30 scenarios + resilience": solve(D, S, beta=0.03),
}
out = {k: solve(D, test, fix=r["design"]) for k, r in designs.items()}
for k, r in out.items():
    print(f"{k:26}", show(r))
print(
    f"value of the stochastic solution on 200 new futures: {1 - out['30 scenarios']['cost'] / out['average future']['cost']:.1%}"
)
```

We judge all designs on **new** futures that no model has seen. The promised cost of a model does not count.

## Step 7: the two goals

```python cap="Cost against emissions, with a loose and a strict resilience rule"
S15 = S[:15]  # fewer scenarios, because we solve many models

def front(beta, k=5):
    lo, hi = (
        solve(D, S15, beta=beta, goal="co2", seconds=30.0)["co2"],
        solve(D, S15, beta=beta)["co2"],
    )
    return [
        solve(D, S15, eps=e + 1, beta=beta, seconds=25.0, gap=4e-3)
        for e in np.linspace(hi, lo + 0.02 * (hi - lo), k)
    ]

F = {
    "at most 12% unserved in bad futures": front(0.12),
    "at most 3% unserved in bad futures": front(0.03),
}
for k, f in F.items():
    plt.plot(
        [r["co2"] / 1000 for r in f],
        [r["cost"] / 1000 for r in f],
        "o-",
        label=k,
    )
plt.xlabel("Expected emissions (tonnes)")
plt.ylabel("Expected cost (thousand)")
plt.legend()
plt.show()
for k, f in F.items():
    print(
        f"{k:36} first quarter of the CO2 saving costs {f[1]['cost'] / f[0]['cost'] - 1:.1%},  all of it {f[-1]['cost'] / f[0]['cost'] - 1:.1%}   (CO2 {f[0]['co2']:.0f} -> {f[-1]['co2']:.0f})"
    )
```

::: warn A trap that we fell into
In the first version of this chapter, one curve had no resilience rule at all. The "cleanest" plan then cut emissions by nearly 40%. How? After each failure it simply stopped serving the customers. No product, no emissions. The model did exactly what we wrote, not what we meant. Always look at the **service** when you minimise emissions.
:::

## Step 8: how much protection?

```python cap="The price of resilience, and how the design reaches it"
betas = [0.12, 0.08, 0.05, 0.03, 0.015, 0.0]
R = [solve(D, S, beta=b_) for b_ in betas]
fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9))
ax[0].plot(
    [100 * b_ for b_ in betas],
    [100 * (r["cost"] / base["cost"] - 1) for r in R],
    "o-",
)
ax[0].set_xlabel("Allowed unserved share in the worst 10% (%)")
ax[0].set_ylabel("Extra cost (%)")
ax[0].invert_xaxis()
ax[1].bar(range(len(R)), [r["backup"] for r in R], color="C1")
ax[1].set_xticks(range(len(R)), [f"{b_:.1%}" for b_ in betas], fontsize=8)
ax[1].set_ylabel("Reserved backup")
plt.tight_layout()
plt.show()
for b_, r in zip(betas, R):
    print(
        f"limit {b_:5.1%}: extra cost {r['cost'] / base['cost'] - 1:6.2%}, CO2 {r['co2'] / base['co2'] - 1:+.2%}, plants {len(r['plants'])}, centres {len(r['centres'])}, backup {r['backup']:.0f}"
    )
```

## Step 9: what drives the result?

One number at a time, ±30%. This is the tornado chart of Chapter 34.

```python cap="The most uncertain input is not always the most important one"
import copy

rows = []
for name, attr in {
    "price of new material": "new",
    "transport per km": "km",
    "plant fixed cost": "fP",
    "centre fixed cost": "fG",
    "backup fee": "fee",
    "recycling yield": "eta",
}.items():
    v = []
    for f in (0.7, 1.3):
        E = copy.copy(D)
        x = getattr(D, attr)
        setattr(E, attr, min(x * f, 1.0) if attr == "eta" else x * f)
        r = solve(E, S[:15], beta=0.03, seconds=30.0)
        v.append((r["cost"], len(r["centres"]), len(r["plants"])))
    rows.append((name, v))
b0 = solve(D, S[:15], beta=0.03)["cost"]
rows.sort(key=lambda q: abs(q[1][1][0] - q[1][0][0]))
fig, ax = plt.subplots(figsize=(6.8, 2.9))
for i, (n_, v) in enumerate(rows):
    ax.barh(i, 100 * (v[0][0] / b0 - 1), color="C0")
    ax.barh(i, 100 * (v[1][0] / b0 - 1), color="C1")
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set_xlabel("Change of the total cost (%)   blue: -30%, orange: +30%")
plt.show()
for n_, v in rows[::-1]:
    print(
        f"{n_:22} cost {v[0][0] / b0 - 1:+.1%} / {v[1][0] / b0 - 1:+.1%}    centres {v[0][1]} / {v[1][1]}    plants {v[0][2]} / {v[1][2]}"
    )
```

## Step 10: from numbers to sentences

Let the code write the facts, so that no number is copied wrongly. The interpretation is your job.

```python
r3 = R[betas.index(0.03)]
k0 = R[-1]
print(
    f"1. Keeping the unserved share in the worst 10% of futures below 3% raises the expected cost by {r3['cost'] / base['cost'] - 1:.1%}."
)
print(
    f"2. Full protection costs {k0['cost'] / base['cost'] - 1:.1%} and needs {k0['backup']:.0f} units of backup and {len(k0['plants'])} plants (base: {len(base['plants'])})."
)
print(
    f"3. Emissions change by {r3['co2'] / base['co2'] - 1:+.2%} under the 3% rule."
)
print(
    f"4. On 200 new futures the resilient design serves {out['30 scenarios + resilience']['service']:.2%} of demand; the design for the average future serves {out['average future']['service']:.2%}."
)
```

Now open the drawer. Was your guess right? If yes, how surprising is the result for others? If not, why not? The most interesting paragraph of a paper often begins with "Contrary to our expectation ...".

::: warn What this study does not show
Name the limits yourself, before a reviewer does. Our data are artificial. There is one network and one seed for the geography. Failures hit one plant at a time. In Step 7 we used only 15 scenarios and small time limits. The return rate does not react to prices. The scenarios number 30, and we did not measure the SAA gap (Chapter 18). A real paper must repair at least the second and the last point.
:::

## Your turn: eight directions

Each of them can grow into a thesis. Begin with this chapter's code and change **one** thing.

1. **Returns that react:** a deposit or reward changes the return rate (Chapters 11 and 25).
2. **Regional failures** and recovery over several periods (Chapter 26).
3. **Distributionally robust** version for few data (Chapter 19). Does the design change?
4. **Benders decomposition** for 500 scenarios and 100 cities (Chapter 15).
5. **Learning:** a GNN predicts the open plants for new cities (Chapter 30).
6. **Policy:** the state sets the subsidy, the company reacts (Chapter 21).
7. **Fairness:** collection service for poor and rich districts (Chapter 28).
8. **Real data** from one company or one city. This is the hardest, and the most valuable.

## Going deeper: a plan for twelve months

| Months | Work | Result on the table |
|---|---|---|
| 1-2 | reading, talks with practitioners | gap table, question on one page |
| 3 | smallest model (5 cities), checked by hand | working code, tests |
| 4-5 | complete model, data | base case, first figure |
| 6-7 | method, if the solver is too slow | comparison on 30 instances |
| 8-9 | experiments, sensitivity | all tables from one script |
| 10-11 | writing, friendly readers | full draft |
| 12 | revision, repository, submission | paper, code with a DOI |

Three pieces of advice from many theses. **Keep a working version from month 3 on,** and improve it in small steps. **Write from the first month:** the text shows you what you have not understood. **Show unfinished work** every two weeks. Hiding problems from a supervisor is the most expensive algorithm of all.

**How good is good enough?** A paper is finished when a critical colleague cannot find a question that you have not answered or honestly named as a limit.

::: challenge
Do it. Choose one direction from the list. Set a date twelve weeks from today. Tell a friend the date.
:::

::: quiz
Q: On which futures must the final comparison of designs be made?
- On the scenarios used in the optimisation
+ On new futures that no model has seen
- On the average future
! Otherwise you measure how well the plan fits its own sample.
Q: Why do we let the code print the sentences with results?
- It saves paper
+ Numbers in the text always agree with the newest run
- The language is better
! Copied numbers become outdated quietly.
Q: What belongs in the limits section?
+ Every assumption that could change the conclusion
- Only problems that the reviewers found
- Nothing, it weakens the paper
! Naming limits yourself builds trust.
:::

::: try
1. Change the seed of `Case` to three other values. Which of the four sentences stay true?
2. Raise the probability of a failure from 25% to 50%. What does the model buy: plants or backup?
3. Compute the SAA gap for this model with the method of Chapter 18.
:::

::: answer
```python
for sd in (11, 12, 13):
    Q = Case(sd)
    sc = Q.scenarios(15, 1)
    a_, b_ = solve(Q, sc, seconds=30.0), solve(Q, sc, beta=0.03, seconds=30.0)
    print(
        f"network {sd}: extra cost of the 3% rule {b_['cost'] / a_['cost'] - 1:.2%}, CO2 {b_['co2'] / a_['co2'] - 1:+.2%}, plants {len(a_['plants'])} -> {len(b_['plants'])}, backup {a_['backup']:.0f} -> {b_['backup']:.0f}"
    )
```
If a sentence is true for one network only, it is an anecdote. If it is true for thirty, it is a finding.
:::

::: papers
- M. Fattahi and K. Govindan (2017), *Integrated forward/reverse logistics network design under uncertainty with pricing for collection of used products*, Annals of Operations Research 253.
- S. Ahmed and A. Shapiro (2002), *The Sample Average Approximation Method for Stochastic Programs with Integer Recourse*, Optimization Online.
- Everything in the lists of Chapters 18, 25 and 26.
:::
