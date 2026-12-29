# Chapter 27: Coordination, Contracts and the Bullwhip Effect
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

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

from scipy.optimize import brentq

old_s, old_m = chain_(qr) - (w_opt - c) * qr, (w_opt - c) * qr
b = brentq(lambda b: buyback(b)[3] - old_m, 1, 99)
w, q, s, m = buyback(b)
print(
    f"buyback at {b:.1f}, price {w:.1f}: supplier {m:.0f} (as before), shop {s:.0f} in place of {old_s:.0f}"
)
