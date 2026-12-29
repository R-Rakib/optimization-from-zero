---
title: Coordination, Contracts and the Bullwhip Effect
part: 4
time: 55 min
lead: Every company in the chain does its best, and the chain as a whole does badly. This chapter explains why, and how a clever contract repairs it.
goals: Reproduce the bullwhip effect and tame it; Understand double marginalisation; Compute contracts that coordinate a chain; Know when they fail
---
## The whip

Customers buy diapers very evenly. In the 1990s, Procter & Gamble saw that the orders of the shops jumped up and down, the orders of the wholesalers even more, and its own orders to suppliers most of all. A small movement of the hand becomes a loud crack at the end of the whip.

{{w:bull}}

Lee, Padmanabhan and Whang (1997) named four causes. None of them needs stupid people.

| Cause | Cure |
|---|---|
| **Demand signal processing:** each stage forecasts from the orders of the next | share the real sales data |
| **Order batching:** one big order per month | smaller, cheaper orders, shared trucks |
| **Price promotions:** everyone buys when it is cheap | stable prices |
| **Shortage gaming:** "I order double, then I get half" | allocate by past sales |

```python cap="Orders at each stage. The customers are almost calm"
import numpy as np
import matplotlib.pyplot as plt

def chain(
    stages=4, weeks=400, L=2, window=5, share=False, smooth=1.0, seed=0
):
    """Order-up-to policy with a moving average. smooth < 1: close only a part of the gap each week."""
    r = np.random.default_rng(seed)
    cust = 100 + r.normal(0, 8, weeks)
    flow, out = cust, [cust]
    for s in range(stages):
        see = cust if share else flow
        orders = np.zeros(weeks)
        S_old = None
        stock = None
        for t in range(weeks):
            f = see[max(0, t - window + 1) : t + 1].mean()
            target = f * (L + 1)
            pos = target if S_old is None else pos - flow[t]
            gap = target - pos
            orders[t] = (
                max(0, f + smooth * (gap - f)) if S_old is not None else f
            )
            pos += orders[t] if S_old is not None else 0
            S_old = target
        flow = orders
        out.append(orders)
    return out

names = ["customers", "shop", "wholesaler", "distributor", "factory"]
a = chain()
fig, ax = plt.subplots(figsize=(7, 3))
for s, k in zip(a[::-1], names[::-1]):
    ax.plot(s[100:160], label=k, lw=1.6)
ax.set_xlabel("Week")
ax.set_ylabel("Order")
ax.legend(ncol=3, fontsize=8)
plt.show()
ratio = lambda o: [
    round(float(x[50:].var() / o[0][50:].var()), 1) for x in o[1:]
]
for n, kw in {
    "as usual": {},
    "shorter lead time": {"L": 1},
    "longer averages (15 weeks)": {"window": 15},
    "smoothed orders": {"smooth": 0.4},
    "shared sales data": {"share": True},
}.items():
    print(
        f"{n:28} variance of orders / variance of customers:",
        ratio(chain(**kw)),
    )
```

::: lines
target = f * (L + 1) || The stock position we want: forecast for the lead time plus one week.
gap - f || When the forecast rises, the target rises (L + 1) times as much. This is the engine of the whip.
share=True || Every stage forecasts from the real customers, not from the orders it receives.
:::

Shared data help, but they do not remove everything. The lead time remains. The classroom version is the **beer game** (Sterman, 1989). Even experienced managers produce the whip, because they forget the goods that are already on the way.

## Double marginalisation

::: story Two shares of one cake
A bakery sells a cake to a café for 60. It costs 20. The café sells it for 100. The café loses 60 for each unsold cake, but the **chain** loses only 20. So the café is more afraid than the chain should be, and orders too few. Both lose. Nobody did anything wrong.
:::

For the whole chain, the critical ratio (Chapter 22) is $(100 - 20)/100 = 80\%$. For the café alone it is $(100 - 60)/100 = 40\%$. The difference is the damage.

```python
from scipy.stats import norm
from scipy.optimize import minimize_scalar

p, c, MU, SD = 100.0, 20.0, 200.0, 60.0
sales = lambda q: q - SD * (
    (q - MU) / SD * norm.cdf((q - MU) / SD) + norm.pdf((q - MU) / SD)
)  # expected sales
quant = lambda r: MU + SD * norm.ppf(np.clip(r, 1e-9, 1 - 1e-9))
chain_ = lambda q: p * sales(q) - c * q
q_star = quant((p - c) / p)
best = chain_(q_star)
w_opt = minimize_scalar(
    lambda w: -(w - c) * quant((p - w) / p), bounds=(c, p), method="bounded"
).x
qr = quant((p - w_opt) / p)
print(
    f"one owner:         order {q_star:.0f}, profit of the chain {best:.0f}"
)
print(
    f"two owners:        the bakery asks {w_opt:.1f}, the cafe orders {qr:.0f}, profit {chain_(qr):.0f} = {chain_(qr) / best:.0%} (bakery {(w_opt - c) * qr:.0f}, cafe {chain_(qr) - (w_opt - c) * qr:.0f})"
)
```

## Contracts that repair it

A contract **coordinates** the chain if the shop, thinking only of itself, orders exactly the quantity that is best for the chain.

- **Buyback:** the supplier takes unsold goods back for $b$ each. The shop's fear shrinks. It coordinates if $w = b + (p - b)c/p$.
- **Revenue share:** the shop pays a low price $w$ and gives a part $1 - \phi$ of the revenue. It coordinates if $w = \phi c$. This contract changed the video rental market around the year 2000.
- **Quantity flexibility:** order 100 now, change later by ±15%.
- **Two-part tariff:** the unit at cost, plus a fixed fee.

```python
def buyback(b):
    w = b + (p - b) * c / p
    q = quant((p - w) / (p - b))
    shop = p * sales(q) + b * (q - sales(q)) - w * q
    return w, q, shop, chain_(q) - shop

def share(phi):
    w = phi * c
    q = quant((phi * p - w) / (phi * p))
    shop = phi * p * sales(q) - w * q
    return w, q, shop, chain_(q) - shop

print("contract             price  order   shop  supplier  chain")
for n, (w, q, s, m) in {
    "buyback b = 30": buyback(30),
    "buyback b = 60": buyback(60),
    "buyback b = 80": buyback(80),
    "revenue share 70%": share(0.7),
    "revenue share 30%": share(0.3),
}.items():
    print(f"{n:20} {w:5.1f} {q:6.0f} {s:6.0f} {m:8.0f} {(s + m) / best:7.0%}")
```

Every row reaches 100% of the chain's profit. The parameter only **divides** the cake. This is the beauty of coordination: first make the cake as large as possible, then negotiate about the pieces. Both partners can be better off than before.

::: warn Why are such contracts not everywhere?
The supplier must know the sales (trust, data). Returned goods cost transport. The shop may put less effort into selling if the supplier carries the risk. And the shop also sells competing products. Cachon (2003) discusses all of this. A paper that only shows "contract X coordinates" with full information was new in 1985.
:::

## Vendor managed inventory

Under **VMI**, the supplier looks after the stock in the shop and decides when to deliver. He sees the real sales and combines deliveries. This is the business reason for the **inventory routing problem** of Chapter 9. Related ideas are CPFR (joint forecasts) and joint replenishment.

## Going deeper: the size of the whip, and hidden information

**A formula.** Chen, Drezner, Ryan and Simchi-Levi (2000) proved for one stage with a moving average over $m$ weeks and a lead time $L$ (counted with the review period):

$$\frac{\text{Var(orders)}}{\text{Var(demand)}} \ge 1 + \frac{2L}{m} + \frac{2L^2}{m^2}$$

For independent demand, and if orders are allowed to become negative, equality holds. Without shared data, the factors of the stages **multiply**. With shared data, the growth is much slower.

```python
def whip(L, m, weeks=400_000, seed=0):
    d = np.random.default_rng(seed).normal(100, 8, weeks)
    cs = np.cumsum(np.r_[0, d])
    ma = (cs[m:] - cs[:-m]) / m
    dd = d[m - 1 :]
    q = (L * (ma[1:] - ma[:-1])) + dd[1:]
    return q.var() / d.var()

for L, m in ((1, 5), (3, 5), (3, 15), (6, 5)):
    print(
        f"L = {L}, m = {m:2}: simulated {whip(L, m):.3f}   formula {1 + 2 * L / m + 2 * L ** 2 / m ** 2:.3f}"
    )
```

**Hidden information.** The supplier does not know whether the shop's own costs are high or low. If he asks, the shop will lie. The solution is a **menu** of contracts, built so that each type chooses the one that was made for it. This is **screening**, or mechanism design. The rules "tell the truth" (incentive compatibility) and "take part" (participation) are linear in the payments, so a small discretised problem is an LP or MILP.

```python
import highspy

types = {"low cost": (5.0, 0.5), "high cost": (25.0, 0.5)}
grid = np.arange(0, 341, 10.0)
rev = np.array(
    [p * sales(q) for q in grid]
)  # shop earns rev(q) - cost * q - payment

def menu(hidden=True):
    h = highspy.Highs()
    h.silent()
    z = {k: h.addBinaries(len(grid)) for k in types}
    pay = {k: h.addVariable(lb=0) for k in types}
    G = range(len(grid))
    val = (
        lambda k, who: h.qsum(
            float(rev[i] - types[who][0] * grid[i]) * z[k][i] for i in G
        )
        - pay[k]
    )
    for k in types:
        h.addConstr(h.qsum(z[k][i] for i in G) == 1)
        h.addConstr(val(k, k) >= 0)  # takes part
        for o in types:
            if hidden and o != k:
                h.addConstr(
                    val(k, k) - val(o, k) >= 0
                )  # does not pretend to be the other type
    h.maximize(
        h.qsum(
            pr * (pay[k] - h.qsum(float(c * grid[i]) * z[k][i] for i in G))
            for k, (_, pr) in types.items()
        )
    )
    return h.getObjectiveValue(), {
        k: (
            float(grid[int(np.argmax([h.val(z[k][i]) for i in G]))]),
            round(h.val(pay[k])),
            round(h.val(val(k, k))),
        )
        for k in types
    }

for hid in (False, True):
    v, m_ = menu(hid)
    print(
        f"costs {'hidden' if hid else 'known '}: supplier earns {v:7.0f}.  (quantity, payment, profit of the shop):",
        m_,
    )
```

With hidden costs, the efficient shop keeps a profit, its **information rent**, and the inefficient one gets a smaller quantity on purpose. This pattern ("no distortion at the top") appears in insurance, taxes and mobile phone plans.

**Behaviour.** In laboratory experiments, people order between the best quantity and the average demand (Schweitzer and Cachon, 2000). This **pull to centre** survives training. Contracts that are equal in theory perform differently with real people. Behavioural operations is a growing field, and you can do a serious experiment with 60 students.

**Coordination in green chains.** A common research setting: a manufacturer invests in cleaner production or collection, and the retailer invests in advertising. Each pays alone, and both gain. Cost-sharing contracts repair a part of the damage. Solve such models by backward induction (Chapter 21), and always compare with the centralised solution.

::: challenge
Give the shop an effort variable $e$: demand rises by $20e$ and costs the shop $e^2 \cdot 50$. Show numerically that a buyback contract now reduces the effort. Then test a buyback with a bonus above a sales target. Does it coordinate again?
:::

::: quiz
Q: What drives the bullwhip effect even with rational managers?
- Laziness
+ Forecasts from orders, together with lead times
- Too little stock
! A small change in the forecast changes the target for the whole lead time.
Q: Why does an independent shop order less than the chain would like?
- It does not know the demand
+ It carries the loss of unsold goods at the wholesale price, not at the real cost
- It has too little space
! This is double marginalisation.
Q: A coordinating contract has a free parameter. What does it do?
+ It divides the profit between the partners
- It changes the total profit
- It sets the demand
! The total is maximal for every value of the parameter.
:::

::: try
1. In `chain`, let every stage order only every fourth week. How large is the whip now?
2. Find the buyback price at which the supplier earns as much as with the simple price contract. What does the shop earn?
3. Make the demand more uncertain (SD = 100). Does the damage of two owners grow?
:::

::: answer
```python
from scipy.optimize import brentq

old_s, old_m = chain_(qr) - (w_opt - c) * qr, (w_opt - c) * qr
b = brentq(lambda b: buyback(b)[3] - old_m, 1, 99)
w, q, s, m = buyback(b)
print(
    f"buyback at {b:.1f}, price {w:.1f}: supplier {m:.0f} (as before), shop {s:.0f} in place of {old_s:.0f}"
)
```
Nobody loses, and the shop wins. That is the sales argument for a contract.
:::

::: papers
- H. L. Lee, V. Padmanabhan and S. Whang (1997), *Information Distortion in a Supply Chain: The Bullwhip Effect*, Management Science 43(4).
- G. P. Cachon (2003), *Supply Chain Coordination with Contracts*, in: Handbooks in Operations Research and Management Science 11.
- F. Chen, Z. Drezner, J. K. Ryan and D. Simchi-Levi (2000), *Quantifying the Bullwhip Effect in a Simple Supply Chain*, Management Science 46(3).
- Book: L. V. Snyder and Z.-J. M. Shen, *Fundamentals of Supply Chain Theory*, 2nd edition (Wiley, 2019). The best next step after this part.
:::
