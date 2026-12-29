# Chapter 22: Forecasting and Inventory
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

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
