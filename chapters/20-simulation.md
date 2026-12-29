---
title: Queues, Simulation, and Optimising a Simulation
part: 3
time: 60 min
lead: Trucks wait at the port, patients wait in the hallway, orders wait in the system. Queues follow surprising laws. And when no formula helps, we build the system in the computer and experiment.
goals: Use the basic queueing formulas; Build a discrete-event simulation; Analyse the output correctly; Choose the best design with few runs
---
## Why do we always wait?

A counter serves 10 customers per hour, and 9 arrive per hour. It should be enough. Yet on average nine people are standing there. Move the slider and watch.

{{w:queue}}

::: story The road at 95%
A road at half capacity flows freely. At 95% it stands still, although there is still "5% space". Cars do not come in a regular rhythm. A small group arrives, the road falls behind, and there is no free time to catch up. **Free capacity is not waste. It is what makes the system able to breathe.**
:::

## Three laws

**Little's law** (1961) is the simplest and most general: *people in the system = arrival rate × time in the system*.

$$L = \lambda W$$

If a warehouse receives 200 boxes a day and holds 3,000 on average, a box stays 15 days. There are no assumptions about distributions.

**The M/M/1 queue:** random arrivals (rate $\lambda$), random service times (rate $\mu$), one server. With the utilisation $\rho = \lambda/\mu$:

$$L = \frac{\rho}{1 - \rho}, \qquad W_q = \frac{\rho}{\mu - \lambda}$$

**Kingman's formula** (1961) works approximately for all distributions with one server. $c_a, c_s$ are the variation coefficients of arrivals and service, and $\tau$ is the mean service time:

$$W_q \approx \underbrace{\frac{\rho}{1 - \rho}}_{\text{load}} \times \underbrace{\frac{c_a^2 + c_s^2}{2}}_{\text{variation}} \times \underbrace{\tau}_{\text{time}}$$

There are exactly three ways to shorten a queue: less load, less variation, shorter service. Appointments work because they reduce $c_a$.

```python
import numpy as np
from math import factorial

def mmc(lam, mu, c):
    """Erlang C: probability of waiting, and mean wait, with c servers."""
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return 1.0, float("inf")
    top = a**c / factorial(c) / (1 - rho)
    pw = top / (sum(a**k / factorial(k) for k in range(c)) + top)
    return pw, pw / (c * mu - lam)

print("one server, 10 per hour:")
[
    print(
        f"  {lam:4} arrivals/h: load {lam / 10:.0%}, mean wait {60 * mmc(lam, 10, 1)[1]:6.1f} min"
    )
    for lam in (5, 8, 9, 9.5, 9.9)
]
print("pooling at 90% load:")
[
    print(
        f"  {c:2} servers together: mean wait {60 * mmc(9 * c, 10, c)[1]:5.1f} min"
    )
    for c in (1, 2, 4, 10)
]
```

The second table shows **pooling** again. One common line for ten counters is far better than ten separate lines, at the same load.

## When formulas end: simulation

Real systems have shift changes, breakdowns, priorities and rush hours. **Discrete-event simulation** jumps from event to event: an arrival, a start, an end. The Python package **SimPy** makes it readable. Here is a warehouse with loading docks and forklifts.

```python
import random
import simpy

def warehouse(docks, forklifts, hours=200, warm=20, seed=0, rate=5.0):
    r = random.Random(seed)
    env = simpy.Environment()
    D, F = simpy.Resource(env, docks), simpy.Resource(env, forklifts)
    stay = []

    def truck(papers, unload):
        t0 = env.now
        with D.request() as d:
            yield d  # wait for a free dock
            yield env.timeout(papers)  # docking and papers
            with F.request() as f:
                yield f  # wait for a forklift
                yield env.timeout(unload)
        if t0 > warm:
            stay.append(env.now - t0)

    def arrivals():
        while True:
            busy = (
                1.5 if 8 <= env.now % 24 < 18 else 0.5
            )  # daytime is busy, the night is quiet
            yield env.timeout(r.expovariate(rate * busy))
            env.process(
                truck(r.uniform(0.05, 0.15), r.gammavariate(4, 0.3 / 4))
            )  # 6 minutes for papers, 18 for unloading, on average

    env.process(arrivals())
    env.run(until=hours)
    return float(np.mean(stay))

for d, f in ((3, 3), (4, 3), (6, 3), (4, 4)):
    print(
        f"{d} docks, {f} forklifts: mean stay {60 * np.mean([warehouse(d, f, seed=s) for s in range(20)]):5.1f} min"
    )
```

::: lines
simpy.Resource(env, docks) || Something limited. Whoever finds it busy waits in line.
yield d || "Stop here until it is my turn." The simulation continues with other trucks.
rate * busy || The arrival rate changes during the day. No simple formula covers this.
warm=20 || The first 20 hours are ignored, because the system starts empty.
:::

## Reading the output correctly

Simulation output is random. Three mistakes appear in papers again and again.

1. **One run.** A single run is one throw of the dice. Make $n$ independent **replications**, and report a confidence interval.
2. **No warm-up.** The empty start makes the results too good.
3. **Different luck.** Comparing design A on a lucky day with design B on a bad day is unfair. Give both the **same random numbers** (*common random numbers*). The difference becomes much more precise.

```python
def ci(x):
    x = np.asarray(x)
    return x.mean(), 1.96 * x.std(ddof=1) / len(x) ** 0.5

a = np.array([60 * warehouse(4, 3, seed=s) for s in range(40)])
same = np.array([60 * warehouse(5, 3, seed=s) for s in range(40)])
other = np.array([60 * warehouse(5, 3, seed=1000 + s) for s in range(40)])
print("4 docks: %.1f ± %.1f min" % ci(a))
print(
    "effect of a 5th dock, different luck: %.2f ± %.2f"
    % (
        a.mean() - other.mean(),
        1.96 * (a.var(ddof=1) / 40 + other.var(ddof=1) / 40) ** 0.5,
    )
)
print("effect of a 5th dock, same seeds:     %.2f ± %.2f" % ci(a - same))
```

::: warn Verification and validation
**Verification:** does the program do what you wanted? Test it against a formula. Remove the day rhythm and use exponential times, and compare with M/M/c. **Validation:** does the model describe reality? Compare with real data. A beautiful simulation of a wrong process is only a cartoon.
:::

```python
def mm_c(c, lam, mu, n=200_000, seed=0):
    r = np.random.default_rng(seed)
    t = r.exponential(1 / lam, n).cumsum()
    s = r.exponential(1 / mu, n)
    free = [0.0] * c
    w = 0.0
    import heapq

    for a_, b_ in zip(t, s):
        f = heapq.heappop(free)
        st = max(a_, f)
        w += st - a_
        heapq.heappush(free, st + b_)
    return w / n

print(
    "verification, 3 servers: formula %.4f, simulation %.4f"
    % (mmc(25, 10, 3)[1], mm_c(3, 25, 10))
)
```

## Optimising with a simulation inside

We want the cheapest warehouse: a dock costs 8 per hour, a forklift 30, and a waiting truck 60. The objective has no formula, and each evaluation is noisy. This is **simulation optimisation**.

| Situation | Method |
|---|---|
| Fewer than about 100 designs | **ranking and selection**: divide the runs cleverly |
| Continuous parameters, slow simulation | **Bayesian optimisation**, response surfaces |
| Many whole-number choices | metaheuristic + replications (Chapter 14) |
| Gradients available | stochastic approximation |

```python
designs = [(d, f) for d in range(2, 8) for f in range(2, 6)]
fixed = np.array([8 * d + 30 * f for d, f in designs])
pool = np.array(
    [
        [fixed[i] + 60 * 5 * warehouse(d, f, 24, 4, s) for s in range(500)]
        for i, (d, f) in enumerate(designs)
    ]
)  # Little's law: trucks present = rate x stay
truth = pool.mean(1)
star = int(truth.argmin())
print(
    "best design (from 500 days each): docks, forklifts =",
    designs[star],
    " cost per hour",
    truth[star].round(1),
    " second best",
    np.sort(truth)[1].round(1),
)

def equal(X, budget):
    return int(X[:, : budget // len(X)].mean(1).argmin())

def ocba(X, budget, first=5):
    """Give more runs to designs that are good or uncertain."""
    k = np.full(len(X), first)
    while k.sum() < budget:
        m, s = np.array(
            [X[i, : k[i]].mean() for i in range(len(X))]
        ), np.array([X[i, : k[i]].std(ddof=1) for i in range(len(X))])
        b = m.argmin()
        gap = np.maximum(m - m[b], 1e-9)
        w = (s / gap) ** 2
        w[b] = 0
        w[b] = s[b] * np.sqrt((w**2 / s**2).sum())
        k[np.argmax(w / w.sum() * (k.sum() + 12) - k)] += 4
    return int(np.argmin([X[i, : k[i]].mean() for i in range(len(X))]))

g = np.random.default_rng(0)
hits = np.zeros(3)
for _ in range(300):
    own = np.array([row[g.permutation(500)] for row in pool])
    same = pool[
        :, g.permutation(500)
    ]  # each design its own days, or the same days for all
    hits += [
        equal(own, 240) == star,
        ocba(own, 240) == star,
        equal(same, 240) == star,
    ]
for name, v in zip(
    (
        "equal runs, different days",
        "OCBA, different days",
        "equal runs, the same days for all",
    ),
    hits / 300,
):
    print(f"{name:36} finds the best design in {v:.0%} of 300 studies")
```

**OCBA** (optimal computing budget allocation, Chen and colleagues, 2000) does not waste runs on hopeless designs. The idea is the same as in clinical trials and A/B tests. But look at the third row. The cheap trick of **the same days for all** beats the clever method here, because the designs are compared fairly. Use common random numbers first. Think about clever methods second. (There are also versions of OCBA that use both.)

## Going deeper: a surrogate for slow simulations

If a single run takes an hour, you can afford perhaps 40 runs. **Bayesian optimisation** fits a cheap model (a Gaussian process) to the results so far. It then asks: where is the expected improvement largest? This balances exploring and exploiting. We tune an (s, S) policy for a shop with a random delivery time.

```python cap="The surrogate learns the valley from few runs (dots)"
import warnings
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import (
    RBF,
    WhiteKernel,
    ConstantKernel as CK,
)

warnings.filterwarnings("ignore")

def shop(s, S, seed, days=400):
    r = np.random.default_rng(seed)
    stock, pipe, c = S, [], 0.0
    for t in range(days):
        stock += sum(q for a_, q in pipe if a_ == t)
        pipe = [(a_, q) for a_, q in pipe if a_ > t]
        d = r.poisson(10)
        c += 1.0 * max(stock - d, 0) + 12 * max(d - stock, 0)
        stock = max(stock - d, 0)
        pos = stock + sum(q for _, q in pipe)
        lead = r.integers(2, 6)
        if pos <= s:
            pipe.append((t + lead, S - pos))
            c += 80
    return c / days

g = np.random.default_rng(0)
box = np.array([[10, 90], [40, 180]])
X = np.c_[g.uniform(*box[0], 12), g.uniform(*box[1], 12)]
X[:, 1] = np.maximum(X[:, 1], X[:, 0] + 5)
f = lambda x, k: shop(int(x[0]), int(x[1]), k)
Y = np.array([f(x, k) for k, x in enumerate(X)])
sc = lambda X: (X - box[:, 0]) / (box[:, 1] - box[:, 0])
grid = np.array(
    [
        (a_, b_)
        for a_ in range(10, 91, 2)
        for b_ in range(40, 181, 4)
        if b_ >= a_ + 5
    ]
)
for it in range(30):
    gp = GP(
        CK(1.0) * RBF([0.3, 0.3]) + WhiteKernel(0.05),
        normalize_y=True,
        random_state=0,
    ).fit(sc(X), Y)
    m, sd = gp.predict(sc(grid), return_std=True)
    z = (gp.predict(sc(X)).min() - m) / sd
    x = grid[int(np.argmax(sd * (z * norm.cdf(z) + norm.pdf(z))))]
    X = np.vstack([X, x])
    Y = np.r_[Y, f(x, 100 + it)]
bo = grid[int(gp.predict(sc(grid)).argmin())]
plt.tricontourf(*grid.T, gp.predict(sc(grid)), 18, cmap="YlOrRd")
plt.colorbar(label="Predicted cost")
plt.scatter(*X.T, s=16, color="black")
plt.scatter(*bo, marker="*", s=220, color="white", edgecolor="black")
plt.xlabel("s")
plt.ylabel("S")
plt.show()
check = lambda x: np.mean([f(x, 9000 + k) for k in range(60)])
rnd = grid[g.integers(len(grid), size=42)]
rb = rnd[int(np.argmin([f(x, 500 + k) for k, x in enumerate(rnd)]))]
print(
    "Bayesian optimisation:",
    bo,
    "true cost %.1f" % check(bo),
    "  best of 42 random runs:",
    rb,
    "true cost %.1f" % check(rb),
)
```

With two parameters and a flat valley, simple random search is just as good, as the last line shows. Bayesian optimisation earns its place when there are more parameters, or when each run is really expensive.

**Variance reduction.** Common random numbers are one trick. *Antithetic* pairs use $u$ and $1 - u$, so that good and bad luck cancel. *Control variates* correct the result with a quantity whose mean you know. They can save 90% of the runs.

**Digital twins.** A digital twin is a simulation that is connected to the real system. Live data keep its state up to date, and it tests decisions before they are made. In supply chain papers the word is often used for a normal simulation. Check three things: is there a live connection, does the model update itself, and does a decision flow back? If not, call it a simulation model, and nobody can criticise you.

::: challenge
Model an emergency department with triage (three priorities), doctors in shifts, and lab tests. Find the doctor schedule with a fixed number of hours that minimises the waiting time of the most urgent patients. Use common random numbers, and prove your winner with a paired confidence interval.
:::

::: quiz
Q: The load rises from 90% to 95%. What happens to the mean wait in an M/M/1 queue?
- It rises by about 5%
+ It about doubles
- It stays the same
! The factor ρ/(1−ρ) goes from 9 to 19.
Q: A process holds 600 units and finishes 50 per day. How long does a unit stay?
+ 12 days
- 30,000 days
- It depends on the distribution
! Little's law: 600 / 50.
Q: Why use the same random numbers for two designs?
- To save memory
- To make the results larger
+ Their difference becomes more precise
! Both designs live through the same days, so luck cancels out.
:::

::: try
1. A call centre gets 100 calls per hour, and a call lasts 5 minutes. How many people are needed so that the mean wait is below 20 seconds?
2. In the warehouse, make all unloading times exactly 18 minutes. How much shorter is the stay? Compare with Kingman's idea.
3. Draw the mean stay against the warm-up time. When does it become stable?
:::

::: answer
```python
c = next(c for c in range(9, 40) if 3600 * mmc(100, 12, c)[1] < 20)
print(
    "people needed:",
    c,
    " mean wait",
    round(3600 * mmc(100, 12, c)[1], 1),
    "s  load",
    f"{100 / 12 / c:.0%}",
)
```
:::

::: papers
- J. D. C. Little (1961), *A Proof for the Queuing Formula: L = λW*, Operations Research 9(3).
- J. F. C. Kingman (1961), *The single server queue in heavy traffic*, Mathematical Proceedings of the Cambridge Philosophical Society 57(4).
- C.-H. Chen, J. Lin, E. Yücesan and S. E. Chick (2000), *Simulation Budget Allocation for Further Enhancing the Efficiency of Ordinal Optimization*, Discrete Event Dynamic Systems 10.
- Book: A. M. Law, *Simulation Modeling and Analysis*, 5th edition (McGraw-Hill, 2015).
:::
