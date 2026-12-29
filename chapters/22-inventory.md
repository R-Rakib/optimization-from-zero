---
title: Forecasting and Inventory
part: 4
time: 70 min
lead: Stock is money that sleeps on a shelf. Too little stock is an empty shelf and an angry customer. This chapter turns this old quarrel into numbers.
goals: Forecast and measure the error honestly; Use EOQ, reorder points and the newsvendor; Set safety stock from a service target; Place stock in a whole network
---
## Why keep stock at all?

There are only a few good reasons: to order in economical amounts (**cycle stock**), to survive surprises (**safety stock**), to prepare for a season (**anticipation stock**), and because goods are on the way (**pipeline stock**). Always ask which of them you are looking at. Each has its own formula.

## How much? The EOQ

Every order costs a fixed amount $K$. Every unit costs $h$ per year in storage. Order often, and you pay for orders. Order rarely, and you pay for storage.

{{w:eoq}}

$$\text{cost}(Q) = K\frac{D}{Q} + h\frac{Q}{2} \quad\Rightarrow\quad Q^* = \sqrt{\frac{2KD}{h}}$$

Ford W. Harris published this **economic order quantity** in 1913. Its most useful property is not the formula but the flat bottom: if you order 50% too much, you pay only about 8% more.

```python
import numpy as np
import matplotlib.pyplot as plt

K, D, h = 1200.0, 9000.0, 6.0
cost = lambda Q: K * D / Q + h * Q / 2
best = (2 * K * D / h) ** 0.5
print(
    "EOQ",
    round(best),
    " orders per year",
    round(D / best, 1),
    " cost",
    round(cost(best)),
)
for f in (0.5, 0.8, 1.25, 1.5, 2):
    print(f"  {f:4} x EOQ -> {cost(f * best) / cost(best) - 1:+.1%}")
tiers = [(0, 50.0), (2500, 48.5), (6000, 47.8)]
i_rate = 0.12  # quantity discounts: from this amount, this price

def total(q, p):
    return K * D / q + i_rate * p * q / 2 + p * D

opt = min(
    (
        total(max(lo, (2 * K * D / (i_rate * p)) ** 0.5), p),
        max(lo, (2 * K * D / (i_rate * p)) ** 0.5),
        p,
    )
    for lo, p in tiers
)
print(f"with discounts: order {opt[1]:.0f} at price {opt[2]}")
```

## Forecasting, briefly and honestly

A forecast has two parts: a number, and an idea of **how wrong it may be**. For inventory, the second part is more important, because safety stock pays for the error.

**Exponential smoothing** moves the forecast a little toward each new value: $\hat y_{t+1} = \hat y_t + \alpha(y_t - \hat y_t)$. With trend and season it becomes Holt-Winters. In the large M competitions, simple methods were often difficult to beat.

```python cap="Test forecasts only on weeks that they have not seen"
import warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
rng = np.random.default_rng(4)
t = np.arange(208)
y = 200 + 0.5 * t + 45 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 16, 208)

def rolling(method, start=156, step=4):
    return np.concatenate(
        [method(y[:k])[:step] for k in range(start, len(y), step)]
    )[: len(y) - start]

def ses(z, a=0.3):
    f = z[0]
    for v in z:
        f += a * (v - f)
    return np.full(4, f)

def hw(z):
    return (
        ExponentialSmoothing(
            z, trend="add", seasonal="add", seasonal_periods=52
        )
        .fit()
        .forecast(4)
    )

F = {
    "last value": rolling(lambda z: np.full(4, z[-1])),
    "same week last year": rolling(lambda z: z[-52:-48]),
    "simple smoothing": rolling(ses),
    "Holt-Winters": rolling(hw),
}
scale = np.abs(
    y[52:156] - y[:104]
).mean()  # error of the seasonal naive rule on the old data
for k, f in F.items():
    e = y[156:] - f
    print(
        f"{k:20} MAE {np.abs(e).mean():5.1f}   bias {e.mean():+6.1f}   MASE {np.abs(e).mean() / scale:.2f}"
    )
plt.plot(t[130:], y[130:], label="demand")
plt.plot(t[156:], F["Holt-Winters"], label="Holt-Winters, 4 weeks ahead")
plt.xlabel("Week")
plt.legend()
plt.show()
```

::: key Three rules for forecasts in inventory
1. Compare with a naive forecast. **MASE** below 1 means better than naive.
2. Watch the **bias**. A constant error in one direction destroys service or fills the shelves.
3. Never use MAPE for slow items. With zeros in the data, it is undefined.
:::

Spare parts are sold rarely: 0, 0, 3, 0, 0, 0, 1. For such **intermittent** demand, use Croston's method (1972), which forecasts the size and the interval separately, or bootstrap the demand over the lead time.

## When? The reorder point

Order when the stock (including orders on the way) falls to $R$. During the lead time $L$, the mean demand is $\mu L$. Everything above it is safety stock:

$$R = \mu L + z\,\sqrt{L\sigma_d^2 + \mu^2\sigma_L^2}$$

The second term under the root is the variation of the **lead time**. It is often much larger than the first! A reliable supplier is worth more than a perfect forecast.

What does "95% service" mean? There are two definitions, and mixing them up is expensive.

- **Cycle service level:** in 95% of the order cycles, nothing is missing.
- **Fill rate:** 95% of all **units** are delivered at once. This is what customers feel.

```python
from scipy.stats import norm
from scipy.optimize import brentq

mu, sd, L, sL = 25.0, 9.0, 8.0, 1.5
Q = 400.0
s = (L * sd**2 + mu**2 * sL**2) ** 0.5
loss = lambda z: norm.pdf(z) - z * (
    1 - norm.cdf(z)
)  # expected shortage in units of sigma
print(
    f"sigma over the lead time: {s:.1f}  (from demand alone {L ** .5 * sd:.1f}, from the supplier {mu * sL:.1f})"
)
z1 = norm.ppf(0.95)
z2 = brentq(lambda z: s * loss(z) / Q - 0.05, -3, 4)
for name, z in (("95% of cycles", z1), ("95% of units ", z2)):
    print(
        f"{name}: safety stock {z * s:6.1f}, reorder point {mu * L + z * s:6.1f}, fill rate {1 - s * loss(z) / Q:.2%}, cycle service {norm.cdf(z):.1%}"
    )

def simulate(R, Q, n=400_000, seed=0):
    r = np.random.default_rng(seed)
    d = np.maximum(0, r.normal(mu, sd, n))
    lead = np.maximum(1, np.rint(r.normal(L, sL, n))).astype(int)
    stock, pos, arr, miss = R, R, {}, 0.0
    for k in range(n):
        stock += arr.pop(k, 0)
        short = max(0, d[k] - max(stock, 0))
        miss += short
        stock -= d[k]
        pos -= d[k]
        if pos <= R:
            arr[k + lead[k]] = arr.get(k + lead[k], 0) + Q
            pos += Q
    return 1 - miss / d.sum()

print(
    "simulated fill rates:",
    [f"{simulate(mu * L + z * s, Q):.1%}" for z in (z1, z2)],
)
```

Two lessons. First, with large orders, "95% of units" needs **no safety stock at all** here, while "95% of cycles" needs a lot. So agree on the definition before you talk about service. Second, the simulation differs from the formula by about one point, because the formula simplifies: it treats time as continuous and the total demand as exactly normal. Simulations like this one protect you from the small lies of beautiful formulas.

## One chance only: the newsvendor

A newspaper is worthless tomorrow. The same is true for fashion, flowers and flu vaccine. You order once, before you know the demand.

{{w:newsv}}

If one unit too few costs $c_u$ (lost profit) and one unit too many costs $c_o$ (loss at clearance), then the best quantity fulfils

$$P(\text{demand} \le Q^*) = \frac{c_u}{c_u + c_o}$$

This **critical ratio** is perhaps the most important formula in supply chain theory. It says: the best service level is not a matter of taste. It follows from money.

::: story The baker
A loaf costs 20 to bake and sells for 60. An unsold loaf brings 5 as animal food. One loaf too few loses 40. One too many loses 15. The ratio is 40/55 = 73%. The baker should bake so much that on 27% of the days the shelf is empty in the evening. An empty shelf is not a mistake. Never having an empty shelf is one.
:::

```python
price, c, salvage = 60, 20, 5
dem = np.random.default_rng(1).gamma(9, 12, 200_000)
ratio = (price - c) / (price - salvage)
Qs = np.quantile(dem, ratio)
profit = lambda q: (
    price * np.minimum(q, dem) + salvage * np.maximum(q - dem, 0) - c * q
).mean()
print(
    f"critical ratio {ratio:.0%}: bake {Qs:.0f}, profit {profit(Qs):.0f}.   Baking the average {dem.mean():.0f}: profit {profit(dem.mean()):.0f}.   Baking for 99%: profit {profit(np.quantile(dem, .99)):.0f}"
)
```

## Many products: ABC and XYZ

Sort the products by yearly turnover. Usually 20% of them make 80% of the money (**A**). **B** and **C** follow. **XYZ** adds how regular the demand is. AX items get automatic, tight control. CZ items get a simple rule, or are made to order. Your time is limited too.

## Going deeper: stock in a network

A product flows through raw material, assembly, central warehouse and shops. Where should the safety stock be? If every stage protects itself, the chain is full of stock.

The **guaranteed service model** (Simpson 1958; Graves and Willems 2000) gives every stage a promise: "I deliver within $S_k$ days". The stage receives after $S_{k-1}$ days, and works for $T_k$ days. So it must cover the **net replenishment time** $\tau_k = S_{k-1} + T_k - S_k$ with stock:

$$\min \sum_k h_k z\sigma\sqrt{S_{k-1} + T_k - S_k} \qquad \text{s.t. } S_k \le S_{k-1} + T_k$$

The root is concave, so the best answers are at the extremes: a stage holds either **no** stock or **enough for everything behind it**. Dynamic programming finds the pattern.

```python
from functools import lru_cache

names, T, hc = (
    ["raw material", "component", "assembly", "central store", "shop"],
    [30, 10, 5, 8, 2],
    [1.0, 2.5, 6.0, 6.5, 9.0],
)
z, sig = 1.645, 40.0

@lru_cache(None)
def best(k, s_in):
    """Cheapest stock for stages k.. if the stage before promises s_in days."""
    if k == len(T):
        return (
            (0.0, ()) if s_in == 0 else (float("inf"), ())
        )  # the customer is served at once
    return min(
        (
            hc[k] * z * sig * (s_in + T[k] - s) ** 0.5 + best(k + 1, s)[0],
            (s,) + best(k + 1, s)[1],
        )
        for s in range(s_in + T[k] + 1)
    )

c_opt, S = best(0, 0)
every = sum(hk * z * sig * tk**0.5 for hk, tk in zip(hc, T))
s_in = 0
for n_, Tk, s_ in zip(names, T, S):
    tau = s_in + Tk - s_
    print(
        f"{n_:14} promises {s_:2} days, covers {tau:2} days, safety stock {z * sig * tau ** .5:6.0f}"
    )
    s_in = s_
print(
    f"cost {c_opt:.0f}, against {every:.0f} if every stage protects itself ({1 - c_opt / every:.0%} less)"
)
```

Some places hold large stock and **decouple** the chain. Others hold none and only pass goods on. Companies such as Hewlett-Packard and Procter & Gamble used this model for real savings. For tree networks a DP works too. General networks need MILP or other methods.

**The other school** is the *stochastic service* model of Clark and Scarf (1960). They proved that for a serial line, a base-stock policy for each **echelon** (this stage and everything after it) is optimal. For spare parts, METRIC (Sherbrooke, 1968) distributes stock between a depot and bases.

**Demand that you never saw.** If the shelf is empty at 3 pm, your sales data show 40, not the true demand of 60. The data are **censored**. If you forecast from sales, you order too little, sell too little, and "confirm" the low forecast. This is a spiral down. In the experiment below, the raw data never tell the shop that 105 is too low. Correct it with the Kaplan-Meier estimator, or model the lost sales.

```python
r = np.random.default_rng(0)
true = r.normal(100, 25, 400)
level = 105.0
naive, fair = [105.0], [105.0]

def km_quantile(sales, sold_out, q):
    o = np.argsort(sales)
    surv, n = 1.0, len(o)
    for k, i in enumerate(o):
        if not sold_out[i]:
            surv *= 1 - 1 / (n - k)
        if 1 - surv >= q:
            return sales[i]
    return sales.max() * 1.05

for path, clever in ((naive, 0), (fair, 1)):
    hist, out = [], []
    for k in range(400):
        Qk = path[-1]
        hist.append(min(true[k], Qk))
        out.append(true[k] > Qk)
        if k % 25 == 24:
            h_, o_ = np.array(hist[-100:]), np.array(out[-100:])
            path.append(
                km_quantile(h_, o_, 0.7) if clever else np.quantile(h_, 0.7)
            )
print("true 70% level:", round(100 + 25 * norm.ppf(0.7), 1))
print("order level from raw sales:     ", np.round(naive[::4], 1))
print("order level, corrected:         ", np.round(fair[::4], 1))
```

::: challenge
Take the public M5 data (Walmart, on Kaggle). For 200 products, compare (a) order-up-to with a normal error and (b) with the empirical quantile of the forecast errors. Report stock against fill rate as a **curve**, not as a single point. The curve that lies lower is the better method.
:::

::: quiz
Q: The order cost K becomes four times larger. The EOQ becomes ...
- four times larger
+ twice as large
- the same
! There is a square root in the formula.
Q: Lost profit per missing unit is 90, loss per unsold unit is 10. Which service level is best?
+ 90%
- 50%
- 99%
! 90 / (90 + 10).
Q: Your supplier becomes unreliable, but the mean lead time is the same. What must you do?
- Nothing
- Order more often
+ Hold more safety stock
! The variation of the lead time enters the safety stock formula.
:::

::: try
1. In the reorder example, compare two investments: halve $\sigma_d$ by a better forecast, or halve $\sigma_L$ by a better supplier.
2. In the network example, make the assembly faster (from 5 to 1 day). Where does the stock move?
3. Find the bias and MASE of the forecast "mean of the same week in the last two years".
:::

::: answer
```python
for n_, a, b in (
    ("today", sd, sL),
    ("better forecast", sd / 2, sL),
    ("better supplier", sd, sL / 2),
):
    print(
        f"{n_:16} safety stock {z1 * (L * a ** 2 + mu ** 2 * b ** 2) ** .5:5.1f}"
    )
f = rolling(lambda q: (q[-52:-48] + q[-104:-100]) / 2)
e = y[156:] - f
print(
    f"two-year mean: bias {e.mean():+.1f}, MASE {np.abs(e).mean() / scale:.2f}"
)
```
The bias shows that the two-year mean ignores the growth.
:::

::: papers
- F. W. Harris (1913), *How Many Parts to Make at Once*, Factory, The Magazine of Management 10. Reprinted in Operations Research 38(6), 1990.
- S. C. Graves and S. P. Willems (2000), *Optimizing Strategic Safety Stock Placement in Supply Chains*, Manufacturing & Service Operations Management 2(1).
- S. Makridakis, E. Spiliotis and V. Assimakopoulos (2022), *M5 accuracy competition: Results, findings, and conclusions*, International Journal of Forecasting 38(4).
- Book: E. A. Silver, D. F. Pyke and D. J. Thomas, *Inventory and Production Management in Supply Chains*, 4th edition (CRC Press, 2017).
:::
