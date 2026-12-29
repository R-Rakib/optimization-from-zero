# Chapter 1: What Operations Research Is, and Your First Model
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy

h = highspy.Highs()
h.silent()                                   # no long report
chairs = h.addVariable(lb=0, name="chairs")
tables = h.addVariable(lb=0, name="tables")

cutting = h.addConstr(2 * chairs + 3 * tables <= 120, name="cutting")
painting = h.addConstr(chairs + 2 * tables <= 70, name="painting")
h.maximize(450 * chairs + 700 * tables)

print(h.modelStatusToString(h.getModelStatus()))
print("chairs:", round(h.val(chairs), 2), " tables:", round(h.val(tables), 2))
print("profit:", h.getObjectiveValue(), "taka")

c, t = h.val(chairs), h.val(tables)
print("cutting hours used: ", 2 * c + 3 * t, "of 120")
print("painting hours used:", c + 2 * t, "of 70")
print(
    "status is optimal:  ",
    h.getModelStatus() == highspy.HighsModelStatus.kOptimal,
)

def tiny(rules):
    m = highspy.Highs()
    m.silent()
    x = m.addVariable(lb=0)
    for low, high in rules:
        m.addConstr(x >= low)
        if high is not None:
            m.addConstr(x <= high)
    m.maximize(x)
    return m.modelStatusToString(m.getModelStatus())

print("x >= 5 and x <= 3:", tiny([(5, 3)]))
print("x >= 5 and nothing else:", tiny([(5, None)]))

import itertools, time

def best_by_force(values, weights, limit):
    best = 0
    for pick in itertools.product((0, 1), repeat=len(values)):
        if sum(w for w, p in zip(weights, pick) if p) <= limit:
            best = max(best, sum(v for v, p in zip(values, pick) if p))
    return best

import random

random.seed(1)
for n in (10, 14, 18):
    v = [random.randint(10, 99) for _ in range(n)]
    w = [random.randint(5, 40) for _ in range(n)]
    t = time.perf_counter()
    force = best_by_force(v, w, sum(w) // 2)
    t = time.perf_counter() - t
    m = highspy.Highs()
    m.silent()
    x = m.addBinaries(n)
    m.addConstr(m.qsum(w[i] * x[i] for i in range(n)) <= sum(w) // 2)
    m.maximize(m.qsum(v[i] * x[i] for i in range(n)))
    print(
        f"{n} items: {2**n:7,} plans; brute force {force}, solver {m.getObjectiveValue():.0f}, equal: {force == round(m.getObjectiveValue())}"
    )

def workshop(paint=70, stool=False):
    m = highspy.Highs()
    m.silent()
    c, t, s = (m.addVariable(lb=0) for _ in range(3))
    if not stool:
        m.addConstr(s <= 0)
    m.addConstr(2 * c + 3 * t + 1 * s <= 120)
    m.addConstr(c + 2 * t + 1.5 * s <= paint)
    m.maximize(450 * c + 700 * t + 300 * s)
    return round(m.getObjectiveValue()), [
        round(m.val(v), 1) for v in (c, t, s)
    ]

print("today:       ", workshop())
print("with overtime:", workshop(paint=80))
print("with stools: ", workshop(stool=True))
