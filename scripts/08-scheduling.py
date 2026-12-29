# Chapter 8: Scheduling, Who Does What, and When
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import itertools

jobs = {
    "A": (7, 9),
    "B": (2, 6),
    "C": (5, 12),
    "D": (3, 8),
    "E": (6, 25),
}  # length, due date

def evaluate(order):
    t = total = late = worst = 0
    for j in order:
        t += jobs[j][0]
        total += t
        late += t > jobs[j][1]
        worst = max(worst, t - jobs[j][1])
    return total / len(jobs), worst, late

def moore():
    keep, t, out = [], 0, []
    for j in sorted(jobs, key=lambda q: jobs[q][1]):
        keep.append(j)
        t += jobs[j][0]
        if t > jobs[j][1]:
            k = max(keep, key=lambda q: jobs[q][0])
            keep.remove(k)
            out.append(k)
            t -= jobs[k][0]
    return keep + out

for name, order in [
    ("as they came", list(jobs)),
    ("shortest first", sorted(jobs, key=lambda j: jobs[j][0])),
    ("earliest due date", sorted(jobs, key=lambda j: jobs[j][1])),
    ("Moore-Hodgson", moore()),
]:
    a, w, l = evaluate(order)
    print(
        f"{name:18} {''.join(order)}   average finish {a:5.1f}   worst delay {w:3}   late jobs {l}"
    )
all_ = [evaluate(o) for o in itertools.permutations(jobs)]
print(
    "best possible, each alone:    ",
    min(a for a, _, _ in all_),
    "              ",
    min(w for _, w, _ in all_),
    "           ",
    min(l for _, _, l in all_),
)

from ortools.sat.python import cp_model
import matplotlib.pyplot as plt

shop = [
    [(0, 3), (1, 2), (2, 2)],
    [(0, 2), (2, 1), (1, 4)],
    [(1, 4), (2, 3), (0, 1)],
    [(2, 5), (0, 2), (1, 2)],
]  # (machine, hours)

def job_shop(shop, seconds=20):
    m = cp_model.CpModel()
    H = sum(p for j in shop for _, p in j)
    machines = {}
    iv = {}
    for j, steps in enumerate(shop):
        for k, (mc, p) in enumerate(steps):
            s = m.new_int_var(0, H, "")
            iv[j, k] = (s, m.new_fixed_size_interval_var(s, p, ""))
            machines.setdefault(mc, []).append(iv[j, k][1])
            if k:
                m.add(s >= iv[j, k - 1][0] + steps[k - 1][1])
    for v in machines.values():
        m.add_no_overlap(v)
    end = m.new_int_var(0, H, "end")
    [
        m.add(end >= iv[j, len(s) - 1][0] + s[-1][1])
        for j, s in enumerate(shop)
    ]
    m.minimize(end)
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = seconds
    sol.parameters.num_workers = 2
    st = sol.solve(m)
    return (
        sol.status_name(st),
        sol.value(end),
        sol.best_objective_bound,
        {k: sol.value(v[0]) for k, v in iv.items()},
    )

status, end, bound, start = job_shop(shop)
print(status, "- finished after", end, "hours")
fig, ax = plt.subplots(figsize=(6.6, 2.2))
for (j, k), s in start.items():
    mc, p = shop[j][k]
    ax.barh(mc, p, left=s, color=f"C{j}", edgecolor="white")
    ax.text(
        s + p / 2,
        mc,
        f"J{j + 1}",
        ha="center",
        va="center",
        color="white",
        fontsize=9,
    )
ax.set_yticks(range(3), ["machine 1", "machine 2", "machine 3"])
ax.set_xlabel("Hours")
ax.grid(False)
plt.show()

import random

random.seed(7)
J, M = 10, 6
big = [
    [(mc, random.randint(1, 20)) for mc in random.sample(range(M), M)]
    for _ in range(J)
]

def dispatch(shop, rule):
    free, ready, nxt, end = (
        [0] * len(shop[0]),
        [0] * len(shop),
        [0] * len(shop),
        0,
    )
    while any(n < len(shop[0]) for n in nxt):
        c = [j for j in range(len(shop)) if nxt[j] < len(shop[0])]
        t = min(max(ready[j], free[shop[j][nxt[j]][0]]) for j in c)
        j = min(
            (j for j in c if max(ready[j], free[shop[j][nxt[j]][0]]) == t),
            key=lambda j: rule(j, nxt[j]),
        )
        mc, p = shop[j][nxt[j]]
        free[mc] = ready[j] = t + p
        end = max(end, t + p)
        nxt[j] += 1
    return end

print("shortest step first:     ", dispatch(big, lambda j, k: big[j][k][1]))
print(
    "most work remaining first:",
    dispatch(big, lambda j, k: -sum(p for _, p in big[j][k:])),
)
s, e, b, _ = job_shop(big)
print("CP-SAT:                   ", e, f"({s}, lower bound {b:.0f})")

def roster(people=8, days=14, need=(2, 2, 1), seed=1):
    m = cp_model.CpModel()
    r = random.Random(seed)
    P, D, S = range(people), range(days), range(3)
    x = {(p, d, s): m.new_bool_var("") for p in P for d in D for s in S}
    for d in D:
        for s in S:
            m.add(sum(x[p, d, s] for p in P) == need[s])  # enough people
        for p in P:
            m.add_at_most_one(x[p, d, s] for s in S)  # one shift a day
    for p in P:
        for d in range(days - 1):
            m.add_implication(
                x[p, d, 2], ~x[p, d + 1, 0]
            )  # no morning after a night
        for d in range(days - 5):
            m.add(
                sum(x[p, k, s] for k in range(d, d + 6) for s in S) <= 5
            )  # a free day in every six
    load = [sum(x[p, d, s] for d in D for s in S) for p in P]
    hi, lo = m.new_int_var(0, days, ""), m.new_int_var(0, days, "")
    for l in load:
        m.add(l <= hi)
        m.add(l >= lo)
    wish = {(p, r.randrange(days)) for p in P for _ in range(3)}
    broken = sum(x[p, d, s] for p, d in wish for s in S)
    m.minimize(10 * (hi - lo) + 3 * broken)
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = 20
    sol.parameters.num_workers = 2
    st = sol.solve(m)
    for p in range(3):
        print(
            f"person {p + 1}: "
            + "".join(
                next(("MEN"[s] for s in S if sol.value(x[p, d, s])), ".")
                for d in D
            )
        )
    print(
        sol.status_name(st),
        "- shifts per person",
        [sol.value(l) for l in load],
        " free days wished:",
        len(wish),
        " not granted:",
        sol.value(broken),
    )

roster()

acts = {
    "design": (4, []),
    "permit": (6, ["design"]),
    "order": (3, ["design"]),
    "base": (5, ["permit"]),
    "steel": (6, ["order"]),
    "build": (7, ["base", "steel"]),
    "paint": (2, ["build"]),
}
early = {}
[
    early.__setitem__(a, max([early[q] + acts[q][0] for q in b], default=0))
    for a, (p, b) in acts.items()
]
end = max(early[a] + acts[a][0] for a in acts)
late = {}
for a in reversed(acts):
    late[a] = (
        min([late[q] for q in acts if a in acts[q][1]], default=end)
        - acts[a][0]
    )
print(
    "project takes",
    end,
    "weeks; critical:",
    [a for a in acts if early[a] == late[a]],
    "; slack:",
    {a: late[a] - early[a] for a in acts if late[a] > early[a]},
)

def johnson(p):
    first = sorted(
        [j for j in range(len(p)) if p[j][0] <= p[j][1]],
        key=lambda j: p[j][0],
    )
    last = sorted(
        [j for j in range(len(p)) if p[j][0] > p[j][1]],
        key=lambda j: -p[j][1],
    )
    return first + last

def makespan(order, p):
    a = b = 0
    for j in order:
        a += p[j][0]
        b = max(a, b) + p[j][1]
    return b

random.seed(0)
ok = 0
for _ in range(100):
    p = [(random.randint(1, 20), random.randint(1, 20)) for _ in range(6)]
    ok += makespan(johnson(p), p) == min(
        makespan(o, p) for o in itertools.permutations(range(6))
    )
print("Johnson's rule was optimal in", ok, "of 100 random cases")

p = [(3, 6), (5, 2), (1, 2), (6, 6), (7, 5)]
o = johnson(p)
print("order", [j + 1 for j in o], " finished after", makespan(o, p))
m = cp_model.CpModel()
H, mach, iv = 40, {}, {}
for j, steps in enumerate(shop):
    for k, (mc, q) in enumerate(steps):
        s = m.new_int_var(0, H, "")
        iv[j, k] = s
        mach.setdefault(mc, []).append(
            m.new_fixed_size_interval_var(s, q, "")
        )
        if k:
            m.add(s >= iv[j, k - 1] + steps[k - 1][1])
mach[1].append(m.new_fixed_size_interval_var(4, 2, "closed"))
[m.add_no_overlap(v) for v in mach.values()]
e = m.new_int_var(0, H, "")
[m.add(e >= iv[j, 2] + s[2][1]) for j, s in enumerate(shop)]
m.minimize(e)
sv = cp_model.CpSolver()
sv.solve(m)
print("with machine 2 closed from 4 to 6:", sv.value(e), "hours")
