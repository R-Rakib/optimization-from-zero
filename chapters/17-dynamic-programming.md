---
title: Dynamic Programming and Decisions Over Time
part: 3
time: 60 min
lead: Today's decision changes tomorrow's choices. Dynamic programming solves such chains backwards, one step at a time, and it is the mathematics behind reinforcement learning.
goals: Split a problem into stages and states; Solve inventory problems under uncertainty; Discover the (s, S) policy by yourself; Understand the curse of dimensionality
---
## Start at the end

::: story The last train
You must be home by midnight. So you ask: when does the last train leave? Then: which bus reaches this train? Then: when must I leave the party? You planned **backwards**, and at each point only one thing mattered: where am I, and what time is it? How you got there is unimportant.
:::

This is Richard Bellman's **principle of optimality** (1957): whatever happened before, the rest of an optimal plan must be optimal from the present state. Three words are enough.

- **State** $s$: everything you must know to decide. Not more, and not less.
- **Decision** $a$, with a cost $c(s, a)$ now.
- **Value** $V_t(s)$: the best cost from here to the end.

$$V_t(s) = \min_a \big\{\, c(s, a) + V_{t+1}(\text{next state}) \,\big\}$$

## A first example: when to order?

A shop knows its demand for the next eight weeks. An order costs 60, whatever its size. Storing one box for a week costs 1. Two facts make it small. You order only when the stock is empty, and an order covers a whole number of weeks. So the state is only "the week in which I stand with empty shelves". This is the **Wagner-Whitin** algorithm (1958).

```python
from functools import lru_cache

need = [20, 35, 10, 44, 25, 12, 40, 18]
ORDER, HOLD = 60, 1

@lru_cache(None)
def V(t):
    if t == len(need):
        return 0, None
    options, storage = [], 0
    for end in range(
        t + 1, len(need) + 1
    ):  # order now for the weeks t .. end-1
        storage += HOLD * (end - 1 - t) * need[end - 1]
        options.append((ORDER + storage + V(end)[0], end))
    return min(options)

t, plan = 0, []
while t < len(need):
    e = V(t)[1]
    plan.append((f"week {t + 1}", sum(need[t:e])))
    t = e
print("best cost", V(0)[0], " orders:", plan)
print(
    "order every week:",
    ORDER * len(need),
    "   order everything at once:",
    ORDER + sum(HOLD * i * d for i, d in enumerate(need)),
)
```

There are $2^7 = 128$ possible plans, and the program needed only 36 small comparisons. For 100 weeks the relation is $6 \times 10^{29}$ to 5,050.

## Adding chance: Markov decision processes

Now demand is uncertain. The next state depends on the decision **and on luck**. This is a **Markov decision process** (MDP). With a discount factor $\gamma < 1$ (money tomorrow is worth a little less), the value satisfies the **Bellman equation**:

$$V(s) = \min_a \Big\{ c(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V(s') \Big\}$$

$V$ appears on both sides. **Value iteration** begins with $V = 0$ and applies the right side again and again. Each round makes the error smaller by the factor $\gamma$, so it must converge.

Example: a shop sells a random number of machines each week (Poisson, mean 6). An order costs 40 plus 10 per piece. Storage costs 2 per piece and week. A lost sale costs 45. How many should you order when $s$ are in stock?

```python cap="The optimal policy was not told any rule. It found one"
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson

MAX, K, unit, hold, lost, gamma = 40, 40.0, 10.0, 2.0, 45.0, 0.98
pmf = poisson.pmf(np.arange(60), 6)
pmf[-1] += 1 - pmf.sum()
y = np.arange(MAX + 1)
dem = np.arange(60)
left = np.maximum(
    y[:, None] - dem[None], 0
)  # y: stock after the order arrived
week = (
    pmf * (hold * left + lost * np.maximum(dem[None] - y[:, None], 0))
).sum(
    1
)  # expected cost of a week that begins with y

def value_iteration(tol=1e-6):
    V, rounds = np.zeros(MAX + 1), 0
    while True:
        after = week + gamma * (pmf * V[left]).sum(
            1
        )  # value of standing at y after ordering
        Q = np.where(
            y[None] >= y[:, None],
            K * (y[None] > y[:, None])
            + unit * (y[None] - y[:, None])
            + after[None],
            np.inf,
        )
        new = Q.min(1)
        rounds += 1
        if np.abs(new - V).max() < tol:
            return new, Q.argmin(1), rounds
        V = new

V_, up_to, rounds = value_iteration()
order = up_to - y
plt.step(y, order, where="mid", lw=2.5)
plt.xlabel("Stock at the start of the week")
plt.ylabel("Order")
plt.show()
s = int(np.where(order > 0)[0].max())
print(
    f"converged after {rounds} rounds. Rule: if stock <= {s}, fill up to {int(up_to[0])}"
)
```

::: lines
left[y, d] || Stock at the end of the week, if it began with y and d were wanted.
after[y] || The future cost if we stand at stock y after ordering.
Q[s, y] || Cost of moving from s up to y. Moving down is forbidden, so it is infinite.
argmin(1) || The best level for each starting stock: the policy.
:::

This is the famous **(s, S) policy**: when the stock falls to $s$ or below, fill it up to $S$. Herbert Scarf proved in 1960 that it is optimal for this kind of problem. A computer that knows nothing about the theorem finds the same rule. Many companies use it in their software every day.

```python
def simulate(rule, weeks=200_000, seed=0):
    r = np.random.default_rng(seed)
    st, cost = 10, 0.0
    for d in r.poisson(6, weeks):
        u = rule(st)
        cost += (K if u else 0) + unit * u
        st += u
        cost += hold * max(st - d, 0) + lost * max(d - st, 0)
        st = max(st - d, 0)
    return cost / weeks

print(
    "optimal policy:           ",
    round(simulate(lambda q: int(order[q])), 2),
    "per week",
)
print(
    "always fill up to 12:     ", round(simulate(lambda q: max(0, 12 - q)), 2)
)
print(
    "order 20 when stock <= 3: ",
    round(simulate(lambda q: 20 if q <= 3 else 0), 2),
)
```

## Three ways to solve an MDP

- **Value iteration:** simple, many cheap rounds.
- **Policy iteration:** take a policy, compute its value exactly (a linear system), improve it, and repeat. Few, expensive rounds.
- **Linear programming:** the largest $V$ with $V(s) \le c(s, a) + \gamma\sum P\,V$ for all $s$ and $a$. The dual variables tell how often each state and action is used. This is useful when extra rules exist, such as a budget over all states.

```python
def policy_iteration():
    pol = np.full(MAX + 1, MAX)
    k = 0
    while True:
        k += 1
        P = np.zeros((MAX + 1, MAX + 1))
        c = np.zeros(MAX + 1)
        for q in range(MAX + 1):
            u = pol[q]
            np.add.at(P[q], left[u], pmf)
            c[q] = K * (u > q) + unit * (u - q) + week[u]
        V = np.linalg.solve(np.eye(MAX + 1) - gamma * P, c)
        after = week + gamma * (pmf * V[left]).sum(1)
        Q = np.where(
            y[None] >= y[:, None],
            K * (y[None] > y[:, None])
            + unit * (y[None] - y[:, None])
            + after[None],
            np.inf,
        )
        new = Q.argmin(1)
        if (new == pol).all():
            return V, pol, k
        pol = new

Vp, pol, k = policy_iteration()
print(
    "policy iteration needed",
    k,
    "rounds; same policy:",
    bool((pol == up_to).all()),
    "; largest difference in value:",
    f"{np.abs(Vp - V_).max():.4f}",
)
```

## The curse of dimensionality

One product with 40 levels: 41 states. Five products: $41^5 \approx 116$ million. Twenty products: more states than atoms in your body. Bellman himself named this the **curse of dimensionality**. The cures all give up exactness.

- **Decompose:** treat products separately, with a price for shared capacity (Chapter 16).
- **Look ahead:** plan the next days with a deterministic or stochastic model, do only the first step, and plan again. This is **rolling horizon**, or model predictive control.
- **Approximate the value** by a simple function or a neural network. This is **approximate dynamic programming**, or reinforcement learning (Chapter 30).
- **Parametrise the policy:** decide that it is of type (s, S), and search only the best $s$ and $S$ by simulation.

::: key Warren Powell's four classes of policies
Every method for decisions over time is one of these, or a mixture: a policy function (order when below $s$), a cost function with extra terms, a value function, or a direct look-ahead. When you read a paper on "real-time optimisation" or "deep reinforcement learning", ask first which class it is.
:::

## Going deeper: perishable stock, and learning the value

**A larger state.** Blood, vaccines and vegetables expire. Now the total stock is not enough. You must know how many units have which age. With a life of 3 days, the state is (units that expire today, units that expire tomorrow). Orders arrive the next morning with the full life. The oldest units are used first.

```python
def perishable(cap=14, mean=4, waste=8.0, short=25.0, disc=0.97, sweeps=250):
    d = np.arange(20)
    p = poisson.pmf(d, mean)
    p[-1] += 1 - p.sum()
    a, b, u = np.meshgrid(
        range(cap + 1), range(cap + 1), range(cap + 1), indexing="ij"
    )
    V = np.zeros((cap + 1, cap + 1))
    C = np.zeros(a.shape)
    nxt = []
    for k, pk in zip(
        d, p
    ):  # a: expires tonight, b: tomorrow, u: ordered now, arrives tomorrow morning
        use_a = np.minimum(a, k)
        use_b = np.minimum(b, k - use_a)
        C += pk * (waste * (a - use_a) + short * (k - use_a - use_b))
        nxt.append((b - use_b, u))
    for _ in range(sweeps):
        Q = C + 1.0 * u + disc * sum(pk * V[n] for pk, n in zip(p, nxt))
        V = Q.min(2)
    return Q.argmin(2), V

pol3, V3 = perishable()
print("order, by (old units, fresh units):")
print("fresh:     ", *[f"{f:3}" for f in range(0, 11, 2)])
for o in (0, 3, 6):
    print(f"old = {o}:   ", *[f"{pol3[o, f]:3}" for f in range(0, 11, 2)])
```

The optimal order depends on the **age**, not only on the total. Compare two shelves with six units each: if all are fresh, order 4. If all are old, order 7. With six old units, a part will be needed tomorrow or thrown away. A simple base-stock rule that only counts units makes mistakes here. This is the core of blood bank research (Chapter 28).

**Learning without a model.** Suppose that nobody tells you the demand distribution. You only see what happens. **Q-learning** (Watkins, 1989) keeps a table $Q(s, a)$ and moves it a little toward what it just observed:

$$Q(s, a) \leftarrow Q(s, a) + \alpha\big(c + \gamma \min_{a'}Q(s', a') - Q(s, a)\big)$$

```python
def q_learning(steps, seed=0, lim=30):
    r = np.random.default_rng(seed)
    Q = np.zeros((lim + 1, lim + 1))
    n = np.zeros_like(Q)
    st = 10
    dm = r.poisson(6, steps)
    u1, rnd = r.random(steps), r.random(steps)
    for k in range(steps):
        lvl = (
            st + int(rnd[k] * (lim + 1 - st))
            if u1[k] < max(0.05, 1 - k / (steps * 0.7))
            else st + int(Q[st, st:].argmin())
        )
        c = (
            (K if lvl > st else 0)
            + unit * (lvl - st)
            + hold * max(lvl - dm[k], 0)
            + lost * max(dm[k] - lvl, 0)
        )
        s2 = max(lvl - dm[k], 0)
        n[st, lvl] += 1
        Q[st, lvl] += (c + gamma * Q[s2, s2:].min() - Q[st, lvl]) * min(
            1, 10 / (10 + n[st, lvl]) ** 0.8
        )
        st = s2
    return lambda q: int(Q[min(q, lim), min(q, lim) :].argmin())

opt = simulate(lambda q: int(order[q]))
for steps in (3_000, 30_000, 600_000):
    print(
        f"Q-learning after {steps:7,} weeks: {simulate(q_learning(steps)) / opt - 1:+.1%} above the optimal cost"
    )
```

Progress is not even steady, because the table is full of half-learned values for a long time. In the end it works, but it needs many thousands of weeks of experience, for **one** product. In reality you would learn inside a simulation. Keep this number in mind when you read about reinforcement learning in supply chains.

**Average cost.** Companies often do not discount. The equation becomes $g + h(s) = \min_a\{c(s,a) + \sum P\,h(s')\}$, where $g$ is the average cost per period, and $h$ says how much better or worse a state is than the average.

::: challenge
A machine gets worse with time: its state is 0 (new) to 10 (broken). Each day it moves up by 0, 1 or 2 with given probabilities. Running costs rise with the state, a planned replacement costs 100, and a breakdown 300. Find the optimal policy. Is it a simple threshold? What changes if you can see the state only by an inspection that costs 5?
:::

::: quiz
Q: What must a state contain?
- The full history
+ Everything about the past that matters for future decisions
- Only the time
! If you need the history, your state is too small.
Q: What does the (s, S) policy say?
- Order S units every s days
+ When the stock is at s or below, fill it up to S
- Keep the stock always at s
! It is optimal when each order has a fixed cost.
Q: Why does value iteration converge?
+ Each round shrinks the error by the discount factor
- The number of states is finite
- The costs are positive
! The Bellman operator is a contraction.
:::

::: try
1. Set the fixed order cost K to zero. What does the policy look like now?
2. Raise the lost-sale cost from 45 to 100. How do s and S change?
3. Solve the knapsack of Chapter 5 with dynamic programming: the state is the remaining capacity.
:::

::: answer
```python
for K_, lost_ in ((40.0, 45.0), (0.0, 45.0), (40.0, 100.0)):
    K, lost = K_, lost_
    week = (
        pmf * (hold * left + lost * np.maximum(dem[None] - y[:, None], 0))
    ).sum(1)
    _, u, _ = value_iteration(1e-4)
    o = u - y
    print(
        f"K = {K_:4}, lost sale = {lost_:5}: s = {int(np.where(o > 0)[0].max()):2}, S = {int(u[0])}"
    )
```
Without a fixed cost you order every week up to the same level. This is the **base-stock policy**.
:::

::: papers
- R. Bellman (1957), *Dynamic Programming* (Princeton). Still a pleasure to read.
- H. M. Wagner and T. M. Whitin (1958), *Dynamic Version of the Economic Lot Size Model*, Management Science 5(1).
- H. Scarf (1960), *The optimality of (S, s) policies in the dynamic inventory problem*.
- Book: W. B. Powell, *Reinforcement Learning and Stochastic Optimization* (Wiley, 2022). One language for all methods.
:::
