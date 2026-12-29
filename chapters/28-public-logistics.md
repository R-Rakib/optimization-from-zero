---
title: Waste, Relief and Blood, Logistics for People
part: 4
time: 65 min
lead: Not every supply chain sells something. Some collect garbage, some bring water after a flood, some keep blood fresh. Here, fairness and time count more than money.
goals: Plan waste collection with fill levels; Place relief goods before a disaster; Manage perishable blood; Put fairness into a model correctly
---
## What is different?

| Commercial | Public and humanitarian |
|---|---|
| maximise profit | save lives, keep a city clean, be fair |
| customers pay | those in need cannot pay |
| demand from history | demand appears suddenly |
| a late delivery costs money | a late delivery costs suffering |

## Waste: collect when it is worth it

Cities usually empty each bin on fixed days. Half of the bins are nearly empty, and some overflow. With sensors or a good forecast, we can choose each day **which** bins to visit, and then find the routes.

::: story Watering plants
You have thirty plants. You could water all of them every Monday. Or you look: the cactus needs nothing, the fern is dry, and the basil next to the fern will be dry tomorrow, so you water it now, because you are standing there anyway. This last thought, "it is close, and it will soon be necessary", is the whole art of inventory routing.
:::

```python
import numpy as np

rng = np.random.default_rng(6)
n = 45
P = np.vstack([[0, 0], rng.uniform(-10, 10, (n, 2))])
D = np.linalg.norm(P[:, None] - P[None], axis=2)
rate = np.r_[0, rng.gamma(2.2, 7, n)].clip(0, 45)
CAP = 900.0  # rate: % of a bin per day

def routes(todo, load):
    """Savings method (Chapter 9) for the chosen bins."""
    R = {i: [i] for i in todo}
    for s, i, j in sorted(
        (
            (D[0, i] + D[0, j] - D[i, j], i, j)
            for i in todo
            for j in todo
            if i < j
        ),
        reverse=True,
    ):
        a, b = R[i], R[j]
        if (
            a is b
            or i not in (a[0], a[-1])
            or j not in (b[0], b[-1])
            or load[a].sum() + load[b].sum() > CAP
        ):
            continue
        a = a[::-1] if a[0] == i else a
        b = b[::-1] if b[-1] == j else b
        new = a + b
        [R.__setitem__(k, new) for k in new]
    return [list(r) for r in {tuple(r) for r in R.values()}]

km = lambda rs: sum(D[a, b] for r in rs for a, b in zip([0] + r, r + [0]))

def city(policy, days=120, seed=1):
    r = np.random.default_rng(seed)
    fill = np.r_[0, r.uniform(0, 60, n)]
    dist = trips = over = visits = 0
    for t in range(days):
        fill[1:] += rate[1:] * r.gamma(6, 1 / 6, n)
        over += (fill > 100).sum()
        todo = policy(t, fill)
        if todo:
            rs = routes(todo, fill)
            dist += km(rs)
            trips += len(rs)
            visits += len(todo)
            fill[todo] = 0
        fill = np.minimum(fill, 160)
    return dist / days, over / days, visits / days

def fixed(k):
    return lambda t, f: list(range(1, n + 1)) if t % k == 0 else []

def threshold(h):
    return lambda t, f: [i for i in range(1, n + 1) if f[i] >= h]

def smart(must, may, detour):
    def pol(t, f):
        S = [i for i in range(1, n + 1) if f[i] + rate[i] * must > 100]
        pool = [
            i
            for i in range(1, n + 1)
            if i not in S and f[i] + rate[i] * (must + 1) > may
        ]
        while S and pool:  # add bins that are close and will be due soon
            i = min(pool, key=lambda i: min(D[i, j] for j in S) / f[i])
            pool.remove(i)
            if min(D[i, j] for j in S) < detour:
                S.append(i)
        return S

    return pol

for name, p in {
    "every 2 days, all bins": fixed(2),
    "every 3 days, all bins": fixed(3),
    "bins above 70%": threshold(70),
    "due soon": smart(1.6, 999, 0),
    "due soon + close neighbours": smart(1.6, 75, 2.5),
}.items():
    a, b, c = city(p)
    print(
        f"{name:28} {a:6.1f} km/day   {b:5.2f} overflowing bins/day   {c:5.1f} visits/day"
    )
```

Compare policies only at the **same** service. A policy that drives less and lets bins overflow is not better. The combination of "must" and "may" bins is the usual structure of modern waste models. A full model decides over a week with a MILP, and is solved with ALNS (Chapter 14) for a real city.

Other waste decisions: where to put transfer stations and treatment plants (Chapter 10, with an **obnoxious facility** goal: not too close to people), and the choice of technology (compost, biogas, incineration), often ranked with MCDM methods (Chapter 13).

## Relief: the hours before and after

Before the storm season we place goods in warehouses. After the storm, roads are broken and the demand is uncertain. This is a perfect two-stage model (Chapter 18), but the objective needs thought. Minimising cost would leave far villages without help.

**Deprivation cost** (Holguín-Veras and colleagues, 2013) measures suffering as a function that grows faster and faster with the waiting time. The tenth hour without water is worse than the first.

```python
import highspy
import pandas as pd

g = np.random.default_rng(3)
V, S = 16, 6
vil, dep = g.uniform(0, 100, (V, 2)), g.uniform(10, 90, (S, 2))
hrs = np.linalg.norm(vil[:, None] - dep[None], axis=2) / 12
people = g.integers(200, 1500, V).astype(float)
STOCK = 3000.0

def storms(k, seed):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        eye = r.uniform(0, 100, 2)
        hit = np.exp(-((np.linalg.norm(vil - eye, axis=1) / 35) ** 2))
        slow = 1 + 3 * np.exp(
            -(
                (
                    np.linalg.norm(
                        (vil[:, None] + dep[None]) / 2 - eye, axis=2
                    )
                    / 25
                )
                ** 2
            )
        )
        out.append((people * hit * r.uniform(0.6, 1), hrs * slow))
    return out

def relief(scen, goal, sites=3):
    """goal: 'time' = total hours, 'pain' = growing deprivation, 'fair' = worst served share, then time."""
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", 30.0)
    q = h.qsum
    y = h.addBinaries(S)
    s = h.addVariables(S, lb=0)
    h.addConstr(q(y[j] for j in range(S)) <= sites)
    h.addConstr(q(s[j] for j in range(S)) <= STOCK)
    obj = 0
    res = []
    for j in range(S):
        h.addConstr(1 * s[j] <= 1500 * y[j])
    for need, T in scen:
        x, u = h.addVariables(V, S, lb=0), h.addVariables(V, lb=0)
        for i in range(V):
            h.addConstr(q(x[i, j] for j in range(S)) + u[i] == float(need[i]))
        for j in range(S):
            h.addConstr(q(x[i, j] for i in range(V)) <= s[j])
        w = T if goal == "time" else (np.exp(0.22 * T) - 1) * 4
        cost = q(
            float(w[i, j]) * x[i, j] for i in range(V) for j in range(S)
        ) + (60 if goal == "time" else 200) * q(u[i] for i in range(V))
        if goal == "fair":
            t = h.addVariable(lb=0, ub=1)
            [h.addConstr(1 * u[i] <= float(need[i]) * t) for i in range(V)]
            cost = cost + 5e4 * t
        obj = obj + cost
        res.append((x, u, need, T))
    h.minimize(obj)
    share, wait, tot = [], [], 0
    for x, u, need, T in res:
        X = np.array([[h.val(x[i, j]) for j in range(S)] for i in range(V)])
        ok = need > 20
        share.append((X.sum(1)[ok] / need[ok]).min())
        hh = np.repeat(T[X > 1], np.maximum(1, X[X > 1] / 10).astype(int))
        wait.append(hh)
        tot += X.sum()
    w = np.concatenate(wait)
    return {
        "depots": [j for j in range(S) if h.val(y[j]) > 0.5],
        "served": tot / sum(k[2].sum() for k in res),
        "worst village served": np.mean(share),
        "mean hours": w.mean(),
        "95% of people within": np.quantile(w, 0.95),
    }

sc = storms(12, 1)
print(
    pd.DataFrame(
        {k: relief(sc, k) for k in ("time", "pain", "fair")}
    ).to_string(float_format=lambda v: f"{v:.2f}")
)
```

The three columns are three opinions about justice. The model cannot choose among them. It can only make them visible, and this is a great service.

## Blood: fresh, scarce, and typed

Red cells live about 42 days, platelets only 5 to 7. Donors come when they like. O-negative can help everyone and is always rare. And the hospital cannot say "sold out".

(After testing and transport, a platelet unit often has only about four useful days left in the hospital.) In Chapter 17 the best order depended on the age of the stock. In practice, a central blood bank also decides **who gets which age**. A common rule is FIFO: give out the oldest first. We test a simple network with a lending rule.

```python
def blood(policy, transfer, days=20_000, life=4, seed=0):
    """Two hospitals, platelets. policy = daily target stock per hospital. transfer: move old units to the busy hospital."""
    r = np.random.default_rng(seed)
    mean = np.array([6.0, 1.2])
    st = np.zeros((2, life), int)
    waste = miss = moved = 0
    need_all = 0  # st[h, a]: units with a days left (a = 0: last day)
    for t in range(days):
        for k in range(2):
            st[k, life - 1] = max(
                0, policy[k] - st[k, : life - 1].sum()
            )  # fresh units arrive in the morning
        if transfer:
            m = (
                st[1, 0]
                if st[1].sum() - st[1, 0] >= 3
                else max(0, st[1, 0] - 1)
            )
            st[1, 0] -= m
            st[0, 0] += m
            moved += m
        need = r.poisson(mean)
        need_all += need.sum()
        for k in range(2):
            left = need[k]
            for a in range(life):
                u = min(left, st[k, a])
                st[k, a] -= u
                left -= u
            miss += left
        waste += st[:, 0].sum()
        st = np.c_[st[:, 1:], np.zeros(2, int)]
    return waste / days, miss / days, moved / days, need_all / days

print("target stock   lending   wasted/day   missing/day   moved/day")
for pol in ((9, 3), (10, 4), (12, 5)):
    for tr in (False, True):
        w, m, mv, _ = blood(pol, tr)
        print(f"{str(pol):12} {str(tr):>8} {w:11.3f} {m:12.3f} {mv:11.2f}")
```

A small hospital needs platelets rarely, but must have them. Many of them expire there. Moving the old units to the large hospital the day before saves them. This is **pooling** once more, now with a clock.

Research on blood includes the location of collection points, donor appointments, matching of blood types, uncertain donors, and disasters, when demand and donations jump at the same time.

## Going deeper: writing fairness into a model

"Fair" can mean many things. Let $u_i$ be what group $i$ gets, for example the share of its need. The family of **α-fair** functions (Mo and Walrand, 2000) joins the most important ideas:

$$W_\alpha(u) = \sum_i \frac{u_i^{1 - \alpha}}{1 - \alpha}, \qquad W_1(u) = \sum_i \ln u_i$$

$\alpha = 0$ is pure efficiency. $\alpha = 1$ is proportional fairness (Nash). $\alpha \to \infty$ is **max-min**: help the poorest first (Rawls). All of them are concave, so we can maximise them.

```python cap="The more weight on fairness, the more the hard-to-reach groups receive"
import cvxpy as cp
import matplotlib.pyplot as plt

r = np.random.default_rng(5)
k = 8
need = r.uniform(40, 120, k)
effort = np.sort(r.uniform(1, 6, k))
BUDGET = 0.45 * (need * effort).sum()
gini = lambda u: np.abs(u[:, None] - u[None]).sum() / (
    2 * len(u) ** 2 * u.mean()
)
fig, ax = plt.subplots(figsize=(6.8, 3))
x = cp.Variable(k)
u = cp.multiply(x, 1 / need)
for j, a in enumerate((0, 1, 2, "max-min")):
    obj = (
        cp.sum(cp.multiply(need, u))
        if a == 0
        else (
            cp.sum(cp.log(u))
            if a == 1
            else -cp.sum(cp.inv_pos(u)) if a == 2 else cp.min(u)
        )
    )
    cp.Problem(
        cp.Maximize(obj), [x >= 0.001, x <= need, effort @ x <= BUDGET]
    ).solve(solver=cp.CLARABEL)
    s = x.value / need
    ax.bar(
        np.arange(k) + 0.2 * j - 0.3,
        100 * s,
        0.2,
        label=f"alpha = {a}" if a != "max-min" else a,
    )
    print(
        f"alpha {str(a):8} people served {x.value.sum() / need.sum():.0%}   worst group {s.min():4.0%}   Gini {gini(s):.2f}"
    )
ax.set_xlabel("Group, from easy to hard to reach")
ax.set_ylabel("Share served (%)")
ax.legend(fontsize=8)
plt.show()
```

**Traps with fairness.**

- Minimising only the **Gini** index or the range can be absurd: giving nobody anything is perfectly equal. Always combine it with efficiency.
- Decide what must be equal: the amount, the share of the need, or the waiting time. This is an ethical choice. Name it.
- Plain max-min ignores everyone except the worst. **Lexicographic** max-min improves the worst first, then the second worst, and so on.
- The **price of fairness** (Bertsimas, Farias and Trichakis, 2011) is the loss of efficiency. Report it, as you report the price of robustness.

**Working with real organisations.** Papers about disasters are often written without a single phone call to an aid agency. Studies that describe the field repeatedly find a gap between models and practice: data that nobody has, goals that nobody uses, plans that need the internet. One interview can be worth more than one more constraint.

::: challenge
Choose an area that you know, such as your own city district. Take the roads from OpenStreetMap, estimate the waste per block from the population, and compare the present fixed schedule with the "must and may" policy. Then talk to a driver for one hour. Which rule did you forget?
:::

::: quiz
Q: A waste policy drives 20% less. What must you also check?
- The colour of the trucks
+ How many bins overflow
- The number of quiz questions
! Compare at equal service, or show both numbers.
Q: Deprivation cost grows with time ...
- in a straight line
+ faster and faster
- only until the first hour
! The tenth hour without water hurts more than the first.
Q: Why is minimising the Gini index alone dangerous?
+ Giving nothing to anyone has a perfect Gini index
- It cannot be calculated
- It is never zero
! Equality alone says nothing about the level.
:::

::: try
1. In the waste model, change `must` from 1.6 to 1.0 and 2.5. Draw kilometres against overflows.
2. In the relief model, allow 5 depots with the same total stock. Who gains most?
3. In the blood model, raise the useful life from 4 to 6 days (new storage technology). How much waste is saved?
:::

::: answer
```python
for m_ in (1.0, 1.3, 1.6, 2.0, 2.5):
    a, b, c = city(smart(m_, 75, 2.5))
    print(f"must = {m_}: {a:6.1f} km/day, {b:5.2f} overflows/day")
print(
    "platelets, life 4 and 6 days: wasted per day",
    [round(float(blood((10, 4), False, life=k)[0]), 3) for k in (4, 6)],
)
```
:::

::: papers
- J. Holguín-Veras et al. (2013), *On the appropriate objective function for post-disaster humanitarian logistics models*, Journal of Operations Management 31(5).
- J. Beliën and H. Forcé (2012), *Supply chain management of blood products: A literature review*, European Journal of Operational Research 217(1).
- J. Beliën, L. De Boeck and J. Van Ackere (2014), *Municipal Solid Waste Collection and Management Problems: A Literature Review*, Transportation Science 48(1).
- D. Bertsimas, V. F. Farias and N. Trichakis (2011), *The Price of Fairness*, Operations Research 59(1).
:::
