# Chapter 4: Duality and Sensitivity, or What Is It Worth?
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np

def workshop(cut=120.0, paint=70.0):
    h = highspy.Highs()
    h.silent()
    c, t = h.addVariable(lb=0), h.addVariable(lb=0)
    r1 = h.addConstr(2 * c + 3 * t <= cut)
    r2 = h.addConstr(c + 2 * t <= paint)
    h.maximize(450 * c + 700 * t)
    return h.getObjectiveValue(), h.constrDual(r1), h.constrDual(r2)

profit, price_cut, price_paint = workshop()
print("price of one cutting hour: ", round(price_cut, 2))
print("price of one painting hour:", round(price_paint, 2))
print(
    "check by solving again:    ",
    round(workshop(cut=121)[0] - profit, 2),
    round(workshop(paint=71)[0] - profit, 2),
)

h = highspy.Highs()
h.silent()
u, v = h.addVariable(lb=0), h.addVariable(lb=0)
h.addConstr(2 * u + v >= 450)
h.addConstr(3 * u + 2 * v >= 700)
h.minimize(120 * u + 70 * v)
print(
    "dual value",
    h.getObjectiveValue(),
    " prices",
    round(h.val(u), 2),
    round(h.val(v), 2),
)

import matplotlib.pyplot as plt

hours = np.arange(0, 181, 2.0)
res = [workshop(cut=x) for x in hours]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
ax[0].plot(hours, [r[0] for r in res], lw=2.5)
ax[0].set_xlabel("Cutting hours")
ax[0].set_ylabel("Best profit")
ax[1].step(hours, [r[1] for r in res], lw=2.5, where="mid")
ax[1].set_xlabel("Cutting hours")
ax[1].set_ylabel("Shadow price")
plt.tight_layout()
plt.show()
ranges = [x for x, r in zip(hours, res) if abs(r[1] - price_cut) < 1e-6]
print(
    "the price of 200 holds from about", ranges[0], "to", ranges[-1], "hours"
)

rng = np.random.default_rng(0)
base = {"price_chair": 450, "price_table": 700, "cut": 120, "paint": 70}

def value(p):
    h = highspy.Highs()
    h.silent()
    c, t = h.addVariable(lb=0), h.addVariable(lb=0)
    h.addConstr(2 * c + 3 * t <= p["cut"])
    h.addConstr(c + 2 * t <= p["paint"])
    h.maximize(p["price_chair"] * c + p["price_table"] * t)
    return h.getObjectiveValue()

F = rng.uniform(-0.2, 0.2, (400, 4))
V = np.array(
    [
        value({k: v * (1 + f) for (k, v), f in zip(base.items(), row)})
        for row in F
    ]
)
corr = {k: np.corrcoef(F[:, i], V)[0, 1] for i, k in enumerate(base)}
for k, r in sorted(corr.items(), key=lambda q: -abs(q[1])):
    print(f"{k:12} explains about {r * r:.0%} of the variation in profit")

A = np.array([[1.0, 1], [-1, 0], [0, -1]])
b = np.array([4.0, -3, -2])  # x+y<=4, x>=3, y>=2
h = highspy.Highs()
h.silent()
h.setOptionValue("presolve", "off")
x = h.addVariables(2, lb=0, out_array=True)
for row, rhs in zip(A, b):
    h.addConstr(h.qsum(row[j] * x[j] for j in range(2)) <= rhs)
h.minimize(0 * x[0])
print(h.modelStatusToString(h.getModelStatus()))
y = np.array([1.0, 1, 1])
print(
    "weights",
    y,
    " combined left side",
    A.T @ y,
    " combined right side",
    b @ y,
    "-> 0 <= -1 is impossible",
)

def plan(pc):
    h = highspy.Highs()
    h.silent()
    c, t = h.addVariable(lb=0), h.addVariable(lb=0)
    h.addConstr(2 * c + 3 * t <= 120)
    h.addConstr(c + 2 * t <= 70)
    h.maximize(pc * c + 700 * t)
    return round(h.val(c), 1), round(h.val(t), 1)

for pc in (340, 360, 460, 470, 500):
    print(pc, plan(pc))
