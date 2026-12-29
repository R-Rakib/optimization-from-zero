---
title: Game Theory and Bilevel Optimisation
part: 3
time: 60 min
lead: So far, one person decided everything. In a supply chain, the supplier, the shop, the state and the competitor all have their own goals. Now we optimise against, and with, other minds.
goals: Find a Nash equilibrium; Solve leader-follower problems; Turn a bilevel model into a MILP; Share costs fairly with the Shapley value
---
## When others think too

::: story Two tea stalls
Two tea stalls stand at the two ends of a street. Customers go to the nearer one. Each owner moves a little toward the middle, to win customers from the other. In the end, both stand side by side in the centre. Nobody can improve alone, although the customers now walk farther than before. This explains many markets, and many political parties.
:::

A **game** has players, strategies and payoffs. A **Nash equilibrium** is a situation in which **no player can improve alone**. It is not necessarily good for all.

The most famous example is the prisoner's dilemma. In logistics, two carriers decide on their price.

```python
import numpy as np
import itertools

A = np.array([[50, 10], [70, 25]])
B = A.T  # rows: carrier 1 (high, low price), columns: carrier 2
names = ["high price", "low price"]

def pure_nash(A, B):
    return [
        (i, j)
        for i, j in itertools.product(*map(range, A.shape))
        if A[i, j] >= A[:, j].max() and B[i, j] >= B[i].max()
    ]

for i, j in pure_nash(A, B):
    print(
        "equilibrium:",
        names[i],
        "/",
        names[j],
        " profits",
        A[i, j],
        B[i, j],
        "   but both high would give",
        A[0, 0],
        B[0, 0],
    )
```

Both choose the low price, and both are poorer than with high prices. (Agreements about prices would solve their problem. They are forbidden, because customers would pay.)

## Mixed strategies and linear programming

In a **zero-sum** game, one player's gain is the other's loss. An inspector and a smuggler are an example. If the inspector always checks at the same place, she loses. She must be **unpredictable** and mix. John von Neumann proved in 1928 that a best mixture exists. It is a linear programme, and the enemy's best mixture is its dual.

```python
import highspy

goods = np.array(
    [90.0, 60, 40, 25]
)  # value of the goods at four border roads
catch = np.where(
    np.eye(4) > 0, 0.1 * goods[:, None], goods[:, None]
)  # columns: checked road; rows: smuggler's road. A check lets only 10% through
h = highspy.Highs()
h.silent()
p = h.addVariables(4, lb=0)
v = h.addVariable(lb=0)
h.addConstr(h.qsum(p[j] for j in range(4)) == 1)
rows = [
    h.addConstr(v - h.qsum(float(catch[i, j]) * p[j] for j in range(4)) >= 0)
    for i in range(4)
]
h.minimize(1 * v)
print(
    "check with probability:",
    [round(h.val(p[j]), 2) for j in range(4)],
    "  expected loss",
    round(h.val(v), 1),
)
print("smuggler's best mixture:", [round(h.constrDual(r), 2) for r in rows])
print("always checking the most valuable road: loss", catch[:, 0].max())
```

Models of this kind protect airports and coast guards in the USA. They were developed by Milind Tambe and colleagues as **security games**.

## Leader and follower

Often the players do not move at the same time. The state sets a tax, then the companies react. A manufacturer sets a price, then the shops order. This is a **Stackelberg game**: the **leader** moves first and foresees the reaction of the **follower**.

$$\max_{x}\; F(x, y^*) \qquad \text{where}\quad y^* \in \arg\min_y \{\, f(x, y) : y \in Y(x) \,\}$$

One optimisation stands inside the rules of another. This is **bilevel optimisation**. Even with only linear functions it is NP-hard.

**Example: tolls.** The state may charge tolls on some roads, and wants income. Drivers take the cheapest way. If the toll is too high, they use the free, longer road.

The trick: the follower solves an LP, so we can replace "is optimal" by its **KKT conditions**: feasible, dual feasible, and complementary (Chapter 4). The complementarity "$x = 0$ or $s = 0$" becomes a binary variable. The result is a MILP.

```python
nodes = 6
roads = {
    (0, 1): (4, 1),
    (1, 3): (3, 1),
    (3, 5): (4, 1),
    (0, 2): (6, 0),
    (2, 4): (8, 0),
    (4, 5): (7, 0),
    (1, 4): (6, 0),
    (2, 3): (5, 0),
    (0, 5): (24, 0),
}  # (time, toll allowed?)
trips = [(0, 5, 10.0), (1, 5, 6.0), (0, 3, 5.0)]  # from, to, cars

def toll_model(M=40.0):
    h = highspy.Highs()
    h.silent()
    T = {
        a: h.addVariable(lb=0, ub=M if t else 0)
        for a, (_, t) in roads.items()
    }
    income = 0
    flows = []
    for s, d, cars in trips:
        x = {a: h.addBinary() for a in roads}
        pi = h.addVariables(nodes, lb=-M * 3, ub=M * 3)
        w = {a: h.addVariable(lb=0) for a in roads}
        for n in range(nodes):
            h.addConstr(
                h.qsum(v for (i, j), v in x.items() if i == n)
                - h.qsum(v for (i, j), v in x.items() if j == n)
                == int(n == s) - int(n == d)
            )
        for (i, j), (c, t) in roads.items():
            h.addConstr(
                pi[i] - pi[j] <= c + T[i, j]
            )  # no shorter way exists (dual feasible)
            h.addConstr(1 * w[i, j] <= M * x[i, j])
            h.addConstr(1 * w[i, j] <= T[i, j])
            h.addConstr(
                1 * w[i, j] >= T[i, j] - M * (1 - x[i, j])
            )  # w = toll paid
        h.addConstr(
            h.qsum(c * x[a] for a, (c, _) in roads.items())
            + h.qsum(w[a] for a in roads)
            == pi[s] - pi[d]
        )  # primal value = dual value: the way is shortest
        income = income + h.qsum(cars * w[a] for a in roads)
        flows.append(x)
    h.maximize(income)
    return (
        h.getObjectiveValue(),
        {a: round(h.val(v), 2) for a, v in T.items() if roads[a][1]},
        [[a for a in roads if h.val(x[a]) > 0.5] for x in flows],
    )

inc, tolls, ways = toll_model()
print("income", round(inc, 1), " tolls", tolls)
[print("  trip", t[:2], "uses", w) for t, w in zip(trips, ways)]
```

::: lines
pi[i] - pi[j] <= c + T || The dual rules of the shortest path. T is a variable now, set by the leader.
w = T * x || A product of a bounded and a binary variable: exact with three rules (Chapter 11).
primal value = dual value || Strong duality in one line. It replaces all the complementarity rules.
:::

::: warn Optimistic or pessimistic?
If two ways cost the driver the same, which one is used? Our model assumes the one that the leader prefers. This is the **optimistic** version. In reality, lower the toll by a coin. Mention this assumption in your paper. Reviewers of bilevel papers always ask.
:::

## Cooperation: who pays what?

Three companies share one truck. Together they save money. How should the cost be divided, so that nobody leaves?

A cost sharing is in the **core** if no group would be cheaper alone. The **Shapley value** (1953) gives each player the average of its additional cost over all orders of joining.

$$\phi_i = \sum_{S \not\ni i} \frac{|S|!\,(n - |S| - 1)!}{n!}\,\big(c(S \cup \{i\}) - c(S)\big)$$

```python
P = np.array([[0, 0], [10, 2], [11, 3], [2, 9], [-8, 5]])
D = np.linalg.norm(P[:, None] - P[None], axis=2)
firms = [1, 2, 3, 4]
tour = lambda S: float(
    min(
        (
            sum(D[a, b] for a, b in zip((0,) + o, o + (0,)))
            for o in itertools.permutations(S)
        ),
        default=0.0,
    )
)
cost = {
    frozenset(S): tour(S)
    for k in range(5)
    for S in itertools.combinations(firms, k)
}
total = cost[frozenset(firms)]
shap = {
    f: np.mean(
        [
            cost[frozenset(o[: o.index(f) + 1])]
            - cost[frozenset(o[: o.index(f)])]
            for o in itertools.permutations(firms)
        ]
    )
    for f in firms
}
print(
    "alone:  ",
    {f: round(tour((f,)), 1) for f in firms},
    " sum",
    round(sum(tour((f,)) for f in firms), 1),
)
print(
    "Shapley:",
    {f: round(float(s), 1) for f, s in shap.items()},
    " sum",
    round(total, 1),
)
print(
    "no group would leave (core):",
    all(sum(shap[f] for f in S) <= c + 1e-9 for S, c in cost.items()),
)
```

Firms 1 and 2 are neighbours, so each pays little more than half of a trip to their corner. The method finds this fairness by itself. The same Shapley value explains predictions of machine learning models.

## Going deeper: equilibria on networks, and interdiction

**Braess's paradox.** Drivers choose the quickest road, and each additional car makes a road slower. In **Wardrop equilibrium** all used ways take equal time. In 1968 Dietrich Braess found that a **new** road can make the trip longer for **everybody**.

```python
from scipy.optimize import minimize

def equilibrium(bridge, cars=6.0, social=False):
    """Three ways: S-A-T, S-B-T, and S-A-B-T over the bridge. Times: 10x, x+50, x+10."""
    use = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]])
    a_, b_ = np.array([10, 1, 1, 10, 1.0]), np.array([0, 50, 50, 0, 10.0])
    k = 1.0 if social else 0.5
    r = minimize(
        lambda f: (k * a_ * (use @ f) ** 2 + b_ * (use @ f)).sum(),
        [cars / 2, cars / 2, 0],
        bounds=[(0, None), (0, None), (0, None if bridge else 0)],
        constraints={"type": "eq", "fun": lambda f: f.sum() - cars},
        options={"ftol": 1e-12},
    )
    q = use @ r.x
    return ((a_ * q + b_) * q).sum() / cars, r.x

print("without the bridge: %.1f min per driver" % equilibrium(False)[0])
print(
    "with the bridge:    %.1f min per driver, cars per way"
    % equilibrium(True)[0],
    equilibrium(True)[1].round(1),
)
print(
    "a clever dispatcher, with the bridge: %.1f min"
    % equilibrium(True, social=True)[0]
)
```

Selfish drivers find the equilibrium by minimising a strange function (Beckmann, 1956), which is not the total time. The ratio between the selfish and the best result is called the **price of anarchy**.

**Interdiction.** An enemy destroys $k$ roads or plants, and we then use what is left. It is a max-min problem: the attacker is the leader. With a third level in front ("which plants shall we protect?") it becomes **defender-attacker-defender** (Brown and colleagues, 2006). Mathematically it is the same as two-stage robust optimisation in Chapter 19, and the same algorithm solves it. The enemy can also be a storm.

**When the follower solves a MILP.** Then there is no duality and no KKT. The general tools are value-function cuts and branch and cut (Fischetti and colleagues, 2017), or reformulation with column-and-constraint generation. This is an active area.

**Competition with capacities and many firms** leads to *generalised* Nash games and equilibrium problems with equilibrium constraints. For learning agents, look at multi-agent reinforcement learning. Its results are often hard to interpret: always compare them with the equilibrium of a small case that you can compute exactly.

::: challenge
Build the government's problem for a circular economy. The state (leader) sets a subsidy per collected tonne and a tax on new material. A manufacturer (follower) chooses new material, recycling and collection effort by an LP. The state wants a recycling rate of 40% at the lowest public cost. Solve it through KKT conditions. Then let the follower be risk averse.
:::

::: quiz
Q: In a Nash equilibrium ...
- everybody gets the best possible result
+ nobody can improve by changing only the own strategy
- the sum of profits is maximal
! The prisoner's dilemma shows that it can be bad for all.
Q: How can a bilevel problem with an LP follower become one model?
- Solve both levels one after the other
+ Replace the follower by its optimality conditions
- Add both objectives
! Primal feasible, dual feasible, and equal values.
Q: What does the core guarantee?
+ No group has a reason to leave the cooperation
- All pay the same
- The total cost is minimal
! It is a stability condition. The core can also be empty.
:::

::: try
1. Two companies sell the same product (Cournot): the price is $100 - q_1 - q_2$, and the unit cost is 10. Find the equilibrium by letting them react in turns.
2. In the toll example, delete the free direct road (0, 5). What happens to the income?
3. Find a game with two pure equilibria (hint: two people want to meet but prefer different cafés).
:::

::: answer
```python
q = [0.0, 0.0]
for k in range(40):
    q[k % 2] = max(0, (90 - q[1 - k % 2]) / 2)
print(
    "each produces",
    round(q[0], 2),
    " price",
    round(100 - sum(q), 2),
    " profit each",
    round((90 - sum(q)) * q[0], 1),
    "  a monopoly would earn",
    45 * 45,
)
print(
    "two cafes:",
    pure_nash(np.array([[3, 0], [0, 2]]), np.array([[2, 0], [0, 3]])),
)
```
:::

::: papers
- J. F. Nash (1950), *Equilibrium points in n-person games*, PNAS 36.
- L. S. Shapley (1953), *A Value for n-Person Games*, Contributions to the Theory of Games II.
- B. Colson, P. Marcotte and G. Savard (2007), *An overview of bilevel optimization*, Annals of Operations Research 153.
- Book: S. Dempe and A. Zemkoho (editors), *Bilevel Optimization: Advances and Next Challenges* (Springer, 2020).
:::
