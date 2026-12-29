---
title: Stochastic Programming
part: 3
time: 65 min
lead: The plan is made today, and the truth arrives tomorrow. Stochastic programming chooses a plan that is good on average, or safe in bad cases, and not only perfect for a single forecast.
goals: Build a two-stage model with scenarios; Measure the value of the stochastic solution; Judge a plan with sample average approximation; Control risk with CVaR
---
## The flaw of averages

::: story The river with an average depth of one metre
A man who cannot swim wants to cross a river. Its average depth is one metre. He drowns. The average was correct, but the deep place was in the middle. A plan for the average demand meets the real demand almost never.
:::

If the cost is not a straight line, the cost of the average is **not** the average cost. This is Jensen's inequality. For supply chains it means: a model with average demand is systematically too optimistic.

## Two stages

- **First stage:** decisions that must be made now: capacity, contracts, locations. They are the same for every future.
- Then a **scenario** $\omega$ appears, with probability $p_\omega$.
- **Second stage (recourse):** decisions that react: transport, overtime, emergency purchases.

$$\min_x\; c^\top x + \sum_\omega p_\omega\, Q(x, \omega), \qquad Q(x, \omega) = \min_y \{ q_\omega^\top y : W y \ge h_\omega - T_\omega x \}$$

Example: a company builds capacity at three plants now. Demand in five regions becomes known later. Unserved demand is bought on the market at a high price.

```python
import highspy
import numpy as np

rng = np.random.default_rng(3)
P, R = 3, 5
build = np.array([22.0, 18, 25])
ship = rng.uniform(3, 20, (P, R)).round(1)
mean = np.array([80.0, 60, 100, 50, 70])
MARKET = 75.0

def scenarios(S, seed):
    g = np.random.default_rng(seed)
    common = g.normal(0, 0.25, (S, 1))
    return np.maximum(0, mean * (1 + common + g.normal(0, 0.25, (S, R))))

def two_stage(D, prob=None, x_fixed=None, risk=0.0, alpha=0.95):
    """D: scenarios x regions. risk = 0: average cost. risk = 1: only CVaR."""
    S = len(D)
    prob = np.full(S, 1 / S) if prob is None else prob
    h = highspy.Highs()
    h.silent()
    x = [
        h.addVariable(
            lb=0 if x_fixed is None else float(x_fixed[p]),
            ub=1e4 if x_fixed is None else float(x_fixed[p]),
        )
        for p in range(P)
    ]
    rec = []
    for s in range(S):
        y, u = h.addVariables(P, R, lb=0), h.addVariables(R, lb=0)
        for p in range(P):
            h.addConstr(h.qsum(y[p, r] for r in range(R)) <= x[p])
        for r in range(R):
            h.addConstr(
                h.qsum(y[p, r] for p in range(P)) + u[r] >= float(D[s, r])
            )
        rec.append(
            h.qsum(ship[p, r] * y[p, r] for p in range(P) for r in range(R))
            + h.qsum(MARKET * u[r] for r in range(R))
        )
    first = h.qsum(build[p] * x[p] for p in range(P))
    mean_ = first + h.qsum(float(prob[s]) * rec[s] for s in range(S))
    obj = mean_
    if risk:
        t, z = h.addVariable(lb=-1e6), h.addVariables(S, lb=0)
        for s in range(S):
            h.addConstr(z[s] >= first + rec[s] - t)
        obj = (1 - risk) * mean_ + risk * (
            t + h.qsum(float(prob[s]) / (1 - alpha) * z[s] for s in range(S))
        )
    h.minimize(obj)
    base = h.val(first)
    return (
        h.getObjectiveValue(),
        np.array([h.val(v) for v in x]),
        np.array([base + h.val(e) for e in rec]),
    )

D = scenarios(200, 1)
v, x, costs = two_stage(D)
print("capacity now:", x.round(1), "  expected cost:", round(v, 1))
```

::: lines
common + individual || Demands move together (economy, weather) and also by themselves.
x[p] || One variable for all scenarios: today we do not know which one will come.
y, u || New variables for each scenario: tomorrow we can react.
rec[s] || The cost of the best reaction in scenario s.
:::

## Was the effort worth it?

Two numbers answer this question. Every stochastic programming paper should report them.

- **VSS**, the *value of the stochastic solution*: how much worse is the plan that was made for the average demand, when it meets the real world?
- **EVPI**, the *expected value of perfect information*: how much would we pay for a crystal ball?

$$\text{VSS} = \text{EEV} - \text{RP}, \qquad \text{EVPI} = \text{RP} - \text{WS}$$

```python
ev, x_ev, _ = two_stage(D.mean(0, keepdims=True))
eev = two_stage(D, x_fixed=x_ev)[0]
ws = np.mean([two_stage(D[s : s + 1])[0] for s in range(len(D))])
print(f"what the average model promises:        {ev:8.1f}")
print(
    f"what its plan really costs (EEV):      {eev:8.1f}   capacity {x_ev.round(1)}"
)
print(
    f"stochastic plan (RP):                  {v:8.1f}   capacity {x.round(1)}"
)
print(f"with a crystal ball (WS):              {ws:8.1f}")
print(
    f"VSS = {eev - v:.1f} ({(eev - v) / v:.1%})   EVPI = {v - ws:.1f} ({(v - ws) / v:.1%})"
)
```

Look at the first two rows. The deterministic model **promises** a cost that reality does not keep. The error is not bad luck. It happens every time.

(In this example, the first and the fourth number are equal. With a crystal ball you build exactly what is needed, so the cost grows in a straight line with demand, and for straight lines the average is allowed. In models with limits, the two numbers differ.)

## How many scenarios?

If demand has a continuous distribution, we draw $N$ samples and solve the model for them. This is **sample average approximation** (SAA). Two traps are waiting.

1. The value for your own sample is too optimistic, because the plan was fitted to it. It is the same as overfitting in machine learning.
2. Another sample gives another plan.

The honest procedure (Mak, Morton and Wood, 1999): solve several independent samples. Their mean estimates a **lower bound**. Then test one plan on a large new sample. This gives an **upper bound**.

```python
def saa(N, reps=8):
    low = [two_stage(scenarios(N, 100 + k)) for k in range(reps)]
    test = scenarios(1500, 999)
    xs = low[0][1]
    big = two_stage(test, x_fixed=xs)
    L = np.array([l[0] for l in low])
    return (
        L.mean(),
        L.std(ddof=1) / reps**0.5,
        big[0],
        big[2].std() / 1500**0.5,
        np.std([l[1].sum() for l in low]),
    )

for N in (5, 25, 100):
    a, sa, b, sb, sp = saa(N)
    print(
        f"N = {N:3}: lower bound {a:7.1f} ± {2 * sa:5.1f}   real cost of a plan {b:7.1f} ± {2 * sb:5.1f}   plans vary by ± {sp:4.1f} units"
    )
```

The lower bound is an estimate, so it can lie a little above the second number by chance. When the two are close, and their ± is small enough for your purpose, the sample is large enough. Write this table in your paper. "We used 10 scenarios" without any test is a frequent reason for rejection.

## Risk: the bad 5%

The average hides disasters. **Value at risk** (VaR) is the cost that is exceeded only in 5% of the cases. **Conditional value at risk** (CVaR) is the **average cost of these worst 5%**. Rockafellar and Uryasev (2000) discovered that CVaR can be written with linear rules:

$$\text{CVaR}_\alpha = \min_t\; t + \frac{1}{1 - \alpha}\sum_\omega p_\omega \max(0,\; \text{cost}_\omega - t)$$

At the optimum, $t$ is the VaR. That is the reason why the code above needs only one extra variable, and one rule per scenario.

```python cap="Paying more on average cuts the bad end of the distribution"
import matplotlib.pyplot as plt

tail = lambda c: np.sort(c)[-max(1, len(c) // 20) :].mean()
test = scenarios(1500, 7)
fig, ax = plt.subplots(figsize=(6.8, 3))
for lam in (0, 0.5, 1):
    xr = two_stage(D, risk=lam)[1]
    c = two_stage(test, x_fixed=xr)[2]
    ax.hist(c, bins=50, histtype="step", lw=2, label=f"weight of risk {lam}")
    print(
        f"weight {lam:3}: capacity {xr.sum():6.1f}   average cost {c.mean():8.1f}   worst 5% {tail(c):8.1f}"
    )
ax.set_xlabel("Cost on new scenarios")
ax.set_ylabel("Count")
ax.legend()
plt.show()
```

CVaR is a **coherent** risk measure: joining two businesses never increases the total risk. VaR does not have this property, and in a MILP it needs a binary variable for each scenario.

## Where do scenarios come from?

- **History:** each past year or week is one scenario. Simple, and correlations are included for free.
- **A distribution** with correlations, and Monte Carlo sampling.
- **Experts:** "port strike", "flood", "boom". Important for rare events that the data do not contain.
- **Scenario reduction:** cluster 5,000 samples to 50 representatives with weights, for example with k-means or the fast forward method of Heitsch and Römisch. Test the plan on the full set afterwards.

```python
from sklearn.cluster import KMeans

full = scenarios(2000, 5)
test2 = scenarios(1500, 8)
for k in (3, 10, 30):
    km = KMeans(k, n_init=3, random_state=0).fit(full)
    xk = two_stage(km.cluster_centers_, np.bincount(km.labels_) / 2000)[1]
    xm = two_stage(full[:k])[1]
    print(
        f"{k:2} scenarios:  clustered {two_stage(test2, x_fixed=xk)[0]:7.1f}    first {k:2} samples {two_stage(test2, x_fixed=xm)[0]:7.1f}"
    )
```

With very few scenarios, luck decides, as the first row shows. From about ten clusters on, a small weighted set works almost as well as thousands of samples.

## Chance constraints

"Serve everybody with a probability of 95%" is a **chance constraint**. With scenarios, a binary variable per scenario says whether it may fail, and at most 5% may. This is a big-M model and slow. For normal distributions and a single rule, there is an exact formula, which you know as **safety stock**: $\mu + z_{0.95}\sigma$.

## Going deeper: many stages, and scenario decomposition

**Multistage.** Real life is decide, observe, decide, observe. The scenarios form a **tree**. Decisions at the same node must be equal, because the decision maker cannot see the future. This rule is called **non-anticipativity**. The tree grows exponentially: 10 branches and 6 stages are a million leaves. Methods: **SDDP** (Pereira and Pinto, 1991), which builds cuts for the value function by sampling and plans the water power of whole countries; **decision rules**, which make the reaction a linear function of the observation; and rolling horizon.

**Two-stage or multistage?** Many supply chain papers fix all production for 12 months in the first stage and call it "stochastic". Always ask: when is this decision really made, and what is known then?

**Progressive hedging** (Rockafellar and Wets, 1991). Each scenario solves its own problem with its own copy $x_s$. Then we pull the copies together with prices and a penalty for the distance to the mean:

$$w_s \leftarrow w_s + \rho(x_s - \bar x), \qquad \min\; f_s(x_s) + w_s^\top x_s + \tfrac{\rho}{2}\lVert x_s - \bar x\rVert^2$$

Each scenario is a separate, small job, so 1,000 computers can work at the same time.

```python cap="The scenarios begin with different opinions and agree step by step"
import cvxpy as cp

S = 8
Ds = scenarios(S, 21)
xs, w, xb, rho = [], np.zeros((S, P)), np.zeros(P), 0.25
X_, Y_, U_ = (
    cp.Variable(P, nonneg=True),
    cp.Variable((P, R), nonneg=True),
    cp.Variable(R, nonneg=True),
)
dd, ww, bb = cp.Parameter(R), cp.Parameter(P), cp.Parameter(P)
base = build @ X_ + cp.sum(cp.multiply(ship, Y_)) + MARKET * cp.sum(U_)
prob = cp.Problem(
    cp.Minimize(base + ww @ X_ + rho / 2 * cp.sum_squares(X_ - bb)),
    [cp.sum(Y_, axis=1) <= X_, cp.sum(Y_, axis=0) + U_ >= dd],
)
track = []
for k in range(60):
    Xs = []
    for s in range(S):
        dd.value, ww.value, bb.value = Ds[s], w[s], xb
        prob.solve(solver=cp.CLARABEL)
        Xs.append(X_.value.copy())
    Xs = np.array(Xs)
    xb = Xs.mean(0)
    w += rho * (Xs - xb)
    track.append(Xs.sum(1))
exact = two_stage(Ds)
plt.plot(track, lw=1.2)
plt.axhline(exact[1].sum(), ls="--", color="black")
plt.xlabel("Round")
plt.ylabel("Total capacity")
plt.show()
print(
    "exact:",
    exact[1].round(1),
    round(exact[0], 1),
    "   progressive hedging:",
    xb.round(1),
    round(two_stage(Ds, x_fixed=xb)[0], 1),
)
```

With integer variables, progressive hedging is a heuristic, but a good one.

**Decision-dependent uncertainty.** Usually we assume that our decisions do not change the probabilities. But advertising changes demand, and maintenance changes the failure rate. Such models are harder and still under-researched.

::: challenge
Build a three-stage model for a seasonal product: order in March, see the first sales in June, order again at a higher price, sell the rest at a loss in September. Compare it with a two-stage model that has no second order. The difference is the **value of flexibility**. For which price of the second order does it vanish?
:::

::: quiz
Q: What does VSS measure?
- The value of better forecasts
+ What you lose by planning with averages only
- The variance of the cost
! It compares two plans in the same uncertain world.
Q: Why is the objective value of a small SAA problem too optimistic?
+ The plan is fitted to exactly these samples
- The solver rounds down
- Small samples have less demand
! It is overfitting. Test the plan on new scenarios.
Q: What is CVaR at 95%?
- The cost that is exceeded in 5% of cases
- The maximal cost
+ The average cost in the worst 5% of cases
! VaR is the border, CVaR is the average beyond it.
:::

::: try
1. Raise the market price from 75 to 200. How do VSS and capacity react?
2. Set the common part of the demand to zero (independent regions). Is less capacity needed? Why?
3. Add a rule: total capacity at most 300. What happens to the CVaR?
:::

::: answer
```python
for MARKET in (30.0, 75.0, 200.0):
    v, x, _ = two_stage(D)
    xe = two_stage(D.mean(0, keepdims=True))[1]
    e = two_stage(D, x_fixed=xe)[0]
    print(
        f"market price {MARKET:5}: capacity {x.sum():6.1f}   VSS {(e - v) / v:.1%}"
    )
MARKET = 75.0
g = np.random.default_rng(1)
ind = np.maximum(0, mean * (1 + g.normal(0, 0.25 * 2**0.5, (200, R))))
print(
    "independent regions: capacity",
    two_stage(ind)[1].sum().round(1),
    "  cost",
    round(two_stage(ind)[0], 1),
)
```
When the market is cheap, you simply buy there. When it is expensive, planning with averages is a costly mistake. Independent regions balance each other: this is risk pooling again.
:::

::: papers
- G. B. Dantzig (1955), *Linear Programming under Uncertainty*, Management Science 1(3-4).
- R. T. Rockafellar and S. Uryasev (2000), *Optimization of conditional value-at-risk*, Journal of Risk 2(3).
- W.-K. Mak, D. P. Morton and R. K. Wood (1999), *Monte Carlo bounding techniques for determining solution quality in stochastic programs*, Operations Research Letters 24.
- Book: J. R. Birge and F. Louveaux, *Introduction to Stochastic Programming*, 2nd edition (Springer, 2011).
:::
