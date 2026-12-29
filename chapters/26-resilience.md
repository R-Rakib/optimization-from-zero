---
title: Risk, Disruption and Resilience
part: 4
time: 65 min
lead: A blocked canal, a flood, a pandemic, a fire in one small factory. Lean chains break easily. This chapter measures how badly, and finds the cheapest protection.
goals: Separate everyday risk from disruption; Measure resilience with numbers; Find hidden weak points; Design a network that bends and does not break
---
## Two kinds of trouble

| | Everyday variation | Disruption |
|---|---|---|
| Example | demand 10% higher | port closed for a month |
| Probability | high | low, often unknown |
| Tool | safety stock, forecasts | second source, spare capacity, plans |

Safety stock for normal weeks does not help against a flood. Tomlin (2006) showed that for **rare and long** disruptions, stock is the wrong medicine, and a second source is the right one. For **frequent and short** ones it is the opposite.

::: story The spare key
You could keep ten umbrellas in ten places, or simply know a neighbour who has your spare key. The first is stock. The second is a relationship. Good protection is often not "more of everything", but one cheap connection at the right place.
:::

## Some words, used carefully

- **Robustness:** the plan keeps working **without** changes.
- **Resilience:** the system loses performance, but **recovers** quickly.
- **Viability** (Ivanov and Dolgui): the system survives for a long time in a changing world.
- **Ripple effect:** a failure travels down the chain, as rings travel on water. (The bullwhip effect of Chapter 27 travels **up**.)

The most used measure is the area that is lost under the performance curve: the **resilience triangle** (Bruneau and colleagues, 2003).

$$\text{loss} = \int_{t_0}^{t_1} \big(100\% - \text{service}(t)\big)\,dt$$

```python cap="Same accident, three preparations. The area under 100% is the damage"
import numpy as np
import matplotlib.pyplot as plt

def chain(
    stock_days=5,
    backup=0.0,
    backup_delay=10,
    down=(20, 50),
    days=100,
    ramp=10,
):
    """Supplier -> factory -> shop. Demand 1 per day. The supplier fails between down[0] and down[1]."""
    raw, goods, serve = float(stock_days), 3.0, []
    for t in range(days):
        sup = (
            0.0
            if down[0] <= t < down[1]
            else min(1.3, 1 + 0.3 * (raw < stock_days))
            * (min(1, (t - down[1] + 1) / ramp) if t >= down[1] else 1)
        )
        if down[0] + backup_delay <= t < down[1] + ramp:
            sup += backup
        raw = min(raw + sup, max(stock_days, 1))
        make = min(raw, 1 + 0.2 * (goods < 3))
        raw -= make
        goods += make
        s = min(goods, 1)
        goods -= s
        serve.append(s)
    return np.array(serve)

for name, kw in {
    "5 days of stock": {},
    "20 days of stock": {"stock_days": 20},
    "5 days + backup supplier (60%)": {"backup": 0.6},
}.items():
    s = chain(**kw)
    plt.plot(100 * s, lw=2, label=name)
    print(
        f"{name:32} lost service {np.sum(1 - s):5.1f} days, lowest {s.min():4.0%}, below 95% for {int((s < .95).sum())} days"
    )
plt.xlabel("Day")
plt.ylabel("Service (%)")
plt.legend(fontsize=8)
plt.show()
```

## Finding the weak point: time to survive

Companies ask: "What is the probability that supplier 17 fails?" Nobody knows. David Simchi-Levi and colleagues turned the question around. Do not ask **why** or **how likely**. Ask: if this node is gone for some weeks, **how much do we lose**?

- **TTR** (time to recover): how long until the node works again?
- **TTS** (time to survive): how long can the chain serve everyone without it?

If TTS < TTR, you have a problem. Ford used this method and found that some of its most dangerous suppliers sold very cheap parts.

```python
import highspy
import pandas as pd

parts = {"steel": 4, "chip": 1, "seat": 1, "screw": 200}
price = {"steel": 90, "chip": 35, "seat": 260, "screw": 0.02}
pipeline = {"steel": 900, "chip": 150, "seat": 80, "screw": 14000}
ttr = {"steel": 2, "chip": 12, "seat": 3, "screw": 6}
sources = {
    "steel": [("A", 260), ("B", 300)],
    "chip": [("C", 105)],
    "seat": [("D", 70), ("E", 60)],
    "screw": [("F", 22000)],
}
DEMAND, MARGIN = 100, 4000  # per week

def impact(node, weeks):
    """Lost profit if this supplier is gone for some weeks: an LP over time that reacts as well as possible."""
    h = highspy.Highs()
    h.silent()
    T = range(weeks)
    car = h.addVariables(weeks, lb=0, ub=DEMAND)
    for p, k in parts.items():
        s = h.addVariables(weeks, lb=0)
        capac = sum(c for n, c in sources[p] if n != node)
        for t in T:
            h.addConstr(
                (s[t - 1] if t else float(pipeline[p]))
                + float(capac)
                - k * car[t]
                >= 1 * s[t]
            )
    h.maximize(h.qsum(car[t] for t in T))
    return MARGIN * (DEMAND * weeks - h.getObjectiveValue())

rows = []
for p, src in sources.items():
    for n, _ in src:
        tts = next((w - 1 for w in range(1, 60) if impact(n, w) > 1), 60)
        rows.append(
            (
                n,
                p,
                round(parts[p] * price[p] * DEMAND),
                ttr[p],
                tts,
                impact(n, ttr[p]) / 1000,
            )
        )
print(
    pd.DataFrame(
        rows,
        columns=[
            "supplier",
            "part",
            "money per week",
            "TTR",
            "TTS",
            "loss (thousand)",
        ],
    )
    .sort_values("loss (thousand)", ascending=False)
    .to_string(index=False)
)
```

Compare the columns "money per week" and "loss". The supplier of the cheap screws is more dangerous than the seller of the expensive seats. Purchasing departments usually watch the money.

## Designing for disruption

Now we decide in advance. Which protections can we buy?

- **Fortify** a site (flood wall, generator).
- **Second source** for each customer, agreed in the contract.
- **Spare capacity** or standard processes, so that plants can replace each other.
- **Strategic stock** close to the market.
- **Flexibility** (Jordan and Graves, 1995): if each plant can also make **one** other product, and these links form a long chain, you get almost all of the benefit of total flexibility.

```python cap="Resilience is cheap at first and expensive at the end"
g = np.random.default_rng(8)
n, m = 24, 11
A, B = g.uniform(0, 100, (n, 2)), g.uniform(0, 100, (m, 2))
c = np.linalg.norm(A[:, None] - B[None], axis=2)
d = g.integers(5, 25, n).astype(float)
cap = g.integers(55, 95, m).astype(float)
f = g.uniform(1500, 2800, m).round()
wall = (0.35 * f).round()
fail = np.where(B[:, 0] < 45, 0.10, 0.03)  # the west is in a flood zone
west = [j for j in range(m) if B[j, 0] < 45]
events = (
    [(1 - fail.sum() - 0.05, [])]
    + [(float(p), [j]) for j, p in enumerate(fail)]
    + [(0.03, west), (0.02, [j for j in range(m) if j not in west])]
)  # nothing, one site, a flood in the west, a storm in the east

def design(weight, budget_pen=150.0):
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", 20.0)
    q = h.qsum
    y, w = h.addBinaries(m), h.addBinaries(m)
    oper, bad = [], []
    for j in range(m):
        h.addConstr(1 * w[j] <= y[j])
    for pr, dead in events:
        x, u = h.addVariables(n, m, lb=0), h.addVariables(n, lb=0)
        for i in range(n):
            h.addConstr(q(x[i, j] for j in range(m)) + u[i] == 1)
            [h.addConstr(1 * x[i, j] <= y[j]) for j in range(m)]
        for j in range(m):
            h.addConstr(
                q(d[i] * x[i, j] for i in range(n))
                <= cap[j] * (w[j] if j in dead else y[j])
            )
        oper.append(
            q(d[i] * c[i, j] * x[i, j] for i in range(n) for j in range(m))
        )
        bad.append(q(float(d[i]) * u[i] for i in range(n)))
    build = q(f[j] * y[j] + wall[j] * w[j] for j in range(m))
    short = q(e[0] * b for e, b in zip(events, bad))
    h.addConstr(1 * bad[0] == 0)
    h.minimize(
        build
        + oper[0]
        + weight * short
        + q(1e-3 * o + b for o, b in zip(oper[1:], bad[1:]))
    )
    return (
        h.val(build) + h.val(oper[0]),
        h.val(short) / d.sum(),
        h.val(bad[-2]) / d.sum(),
        [j for j in range(m) if h.val(y[j]) > 0.5],
        [j for j in range(m) if h.val(w[j]) > 0.5],
    )

res = [design(w) for w in (0, 25, 50, 75, 100, 150, 250, 1000)]
plt.plot(
    [r[0] / res[0][0] * 100 - 100 for r in res],
    [100 * r[1] for r in res],
    "o-",
)
plt.xlabel("Extra cost on normal days (%)")
plt.ylabel("Expected unserved demand (%)")
plt.show()
print("extra cost  expected loss  loss in the great flood  open -> fortified")
for r in res:
    print(
        f"{r[0] / res[0][0] - 1:9.1%} {r[1]:13.2%} {r[2]:17.0%}         {r[3]} -> {r[4]}"
    )
```

This figure is the most important one in a resilience study. The normal question "should we be efficient **or** resilient?" is wrong. The right question is: how far along this curve do we want to go?

::: warn Correlated failures
Two suppliers in the same valley are **one** supplier when the river rises. If your model treats failures as independent, it will happily recommend a "backup" next door. Always include events that hit a whole region, a port or a common sub-supplier.
:::

## Fighting for the same supplies

In a crisis, everyone orders more than they need, and everyone wants the same trucks. Stock on paper is not stock in the hand. Models should include limited market capacity and higher prices during a disruption. The pandemic of 2020 gave us plenty of examples.

## Going deeper: the ripple effect on a network

Which node of a large network is critical? People often use graph measures such as **betweenness**: how many shortest paths go through this node? We compare it with the truth: the lost demand if the node is really removed, with the flow optimised again.

```python
import networkx as nx
from scipy.stats import spearmanr

def random_chain(seed, tiers=(12, 9, 7, 10)):
    r = np.random.default_rng(seed)
    G = nx.DiGraph()
    names = [[(t, i) for i in range(k)] for t, k in enumerate(tiers)]
    dem = r.integers(10, 30, tiers[-1])
    for t in range(3):
        for v in names[t + 1]:
            [
                G.add_edge(names[t][k], v)
                for k in r.choice(tiers[t], r.integers(1, 4), replace=False)
            ]
    for layer in names[:-1]:
        s = r.dirichlet(np.ones(len(layer)) * 2) * dem.sum() * 1.5
        [G.add_node(v, cap=float(k)) for v, k in zip(layer, s)]
    for v, k in zip(names[-1], dem):
        G.add_node(v, cap=float(k))
    return G, names

def served(G, names, dead=None):
    H = nx.DiGraph()
    for v, a in G.nodes(data=True):
        if v != dead:
            H.add_edge((v, "in"), (v, "out"), capacity=a.get("cap", 0.0))
    for a, b in G.edges:
        if dead not in (a, b):
            H.add_edge((a, "out"), (b, "in"), capacity=1e6)
    for v in names[0]:
        if v != dead:
            H.add_edge("S", (v, "in"), capacity=1e6)
    for v in names[-1]:
        H.add_edge((v, "out"), "T", capacity=1e6)
    return nx.maximum_flow_value(H, "S", "T")

cor = {"betweenness": [], "number of links": [], "own capacity": []}
hit = []
for s in range(25):
    G, N = random_chain(s)
    full = served(G, N)
    mid = [v for l in N[:-1] for v in l]
    loss = np.array([full - served(G, N, v) for v in mid])
    bt = nx.betweenness_centrality(G)
    M = {
        "betweenness": [bt[v] for v in mid],
        "number of links": [G.degree(v) for v in mid],
        "own capacity": [G.nodes[v]["cap"] for v in mid],
    }
    for k, x in M.items():
        cor[k].append(spearmanr(x, loss)[0])
    hit.append(np.argmax(M["betweenness"]) == loss.argmax())
for k, v in cor.items():
    print(
        f"rank correlation with the real damage:  {k:16} {np.nanmean(v):.2f}"
    )
print(
    f"the node with the highest betweenness is really the most critical one in {np.mean(hit):.0%} of the networks"
)
```

Graph measures look at the shape of a network. They do not know capacities, stock, or alternatives. Use them for a first look at a huge network without data. For decisions, compute the damage.

**What probability?** For rare events nobody has good data. Three ways out: (1) hidden-probability methods such as TTS, (2) robust or distributionally robust models (Chapter 19), (3) break-even analysis: "the second plant pays off if a flood happens more often than once in 14 years". The third one is wonderful for managers, because they can judge it without a statistics course.

**Dynamic recovery.** Repairing also needs resources. Which road should be reopened first after an earthquake? This is a scheduling problem on a network, with the area above the performance curve as the goal.

**Stress tests.** Banks must prove that they survive certain bad scenarios. Simchi-Levi and Simchi-Levi (2020) proposed the same for critical supply chains such as medicine and food. In such a study, you publish the scenarios and the TTS values, not a single "resilience score".

::: challenge
Extend `design` with a **recovery** decision: after an event, two repair teams choose the order in which sites reopen, and each repair takes 1 to 4 weeks. Minimise the lost area over 12 weeks. How does the possibility of quick repair change the number of walls that you build today?
:::

::: quiz
Q: A supplier needs 8 weeks to recover, and you can survive 3 weeks without it. What follows?
- No action is needed
+ You have a gap of 5 weeks that needs a second source, stock or another design
- The supplier must be replaced at once
! TTS < TTR is the warning sign.
Q: What is the difference between robustness and resilience?
+ A robust system does not change; a resilient one drops and recovers
- They are the same
- Robustness is about money only
! Both are useful, and they are bought with different means.
Q: Which protection is best against rare but very long disruptions?
- More safety stock
+ An additional source
- A better forecast
! Stock for months would be extremely expensive (Tomlin, 2006).
:::

::: try
1. In `chain`, compare a disruption of 30 days with three disruptions of 10 days each. Which protection wins in each case?
2. In the car example, how much stock of chips makes TTS equal to TTR? What does this stock cost?
3. Remove the great flood from the events. How does the design change?
:::

::: answer
```python
need = next(
    s
    for s in range(100, 5000, 10)
    if (pipeline.update(chip=s) or impact("C", 12)) < 1
)
print(
    "chips needed on stock:",
    need,
    "= value",
    need * price["chip"],
    " against a loss of",
    end=" ",
)
pipeline.update(chip=150)
print(int(impact("C", 12)))
```
:::

::: papers
- C. S. Tang (2006), *Perspectives in supply chain risk management*, International Journal of Production Economics 103(2).
- B. Tomlin (2006), *On the Value of Mitigation and Contingency Strategies for Managing Supply Chain Disruption Risks*, Management Science 52(5).
- D. Simchi-Levi et al. (2015), *Identifying Risks and Mitigating Disruptions in the Automotive Supply Chain*, Interfaces 45(5).
- Q. L. Dang, T. Duong, Y. Zhou and Q. Meng (2026), [*Resilience in closed-loop supply chain: a systematic literature review*](https://doi.org/10.1108/IMDS-04-2025-0557), Industrial Management & Data Systems.
:::
