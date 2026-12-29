---
title: Scheduling, Who Does What, and When
part: 2
time: 60 min
lead: Operating rooms, looms, trains and exam halls all need schedules. Small examples look harmless and are among the hardest problems in mathematics. Constraint programming solves many of them surprisingly well.
goals: Use simple rules that are provably optimal; Model a job shop; Solve it with CP-SAT; Plan shifts for people
---
## The language of scheduling

A **job** has a processing time $p_j$, perhaps a release date $r_j$ (not before), a due date $d_j$ and a weight $w_j$. A schedule gives each job a start $s_j$ and a completion time $C_j$. The most common goals are:

| Goal | Meaning |
|---|---|
| **Makespan** $C_{max}$ | when everything is finished |
| **Total completion** $\sum w_jC_j$ | short waiting for all, less stock in progress |
| **Tardiness** $\sum \max(0, C_j - d_j)$ | total delay |
| **Number of late jobs** | how many customers are unhappy |

Papers write a problem as $\alpha \mid \beta \mid \gamma$: machines, special conditions, goal. For example, $1 \mid r_j \mid \sum C_j$ is one machine with release dates and the goal of short completion times.

## Rules that are provably best

On **one** machine, some simple rules are optimal.

- Shortest average waiting: **SPT**, shortest processing time first. With weights: sort by $p_j / w_j$ (Smith's rule).
- Smallest maximum delay: **EDD**, earliest due date first.
- Fewest late jobs: **Moore-Hodgson**. Go through the jobs by due date. When one would be late, throw out the longest job so far.

::: story The queue at the copy shop
Ten students wait at a copy machine. One has 300 pages, the others two or three. If the 300 pages go first, nine people wait for a long time. If they go last, only one waits, and that person would have waited anyway. This is why "shortest first" gives the smallest average waiting time.
:::

```python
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
```

Each rule is optimal for its own goal. (Here "shortest first" is lucky and also has the fewest late jobs. That is not guaranteed.) No rule wins in all three columns. Before you optimise a schedule, agree on the goal.

## The job shop

Now several machines. Each job visits them in its own order. Three rules hold: the steps of a job follow each other, a machine does one thing at a time, and nothing is interrupted.

The classic MILP has a yes-no variable and a big-M rule for every pair of jobs on every machine. The relaxation is weak. With 10 jobs and 10 machines, this formulation already struggles. The famous instance *FT10*, with exactly this size, was published in 1963 and stayed open for about 25 years.

**Constraint programming** (CP) thinks in a different way. The basic object is an **interval** with a start, a length and an end. The rule `no_overlap` says that intervals on a machine may not touch. The solver combines clever deductions about time with the learning methods of SAT solvers.

```python cap="An optimal schedule. Each colour is one job"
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
```

::: lines
new_fixed_size_interval_var(s, p, "") || A block of p hours that begins at s.
m.add(s >= previous end) || The steps of a job follow each other.
m.add_no_overlap(v) || One rule for the whole machine, without any big-M.
sol.best_objective_bound || Like a MILP solver, CP-SAT also gives a bound and a proof.
:::

Here is a larger, random shop, together with the simple rules that many factories use.

```python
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
```

## Planning people

Nurses, drivers and guards need shifts that are fair and legal. Such models have few numbers and many rules, which is ideal for CP-SAT. Its variables are yes-no questions: does person $n$ work shift $s$ on day $d$?

```python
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
```

::: key MILP or CP?
Use **CP-SAT** when the problem is about time, order and logic, and the numbers are whole. Use **MILP** when continuous amounts and costs dominate, such as flows, blending and network design. When in doubt, try both. An afternoon of testing is cheaper than a month of tuning.
:::

## Projects

Building a bridge means many activities with "this before that". The **critical path method** calculates the earliest and latest start of each. Activities without any slack are critical: a delay there delays the bridge. If workers or cranes are scarce, you get the **resource-constrained project scheduling problem** (RCPSP), which CP-SAT handles with the rule `add_cumulative`.

```python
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
```

## Going deeper: bounds, disjunctions and real factories

**Where hardness begins.** $1 \| \sum w_jC_j$ is easy. Add release dates, and it becomes NP-hard. Two machines in a **flow shop** are easy, by Johnson's rule (1954): jobs that are quicker on machine 1 go first, in rising order of time 1, and the others go last, in falling order of time 2. With three machines it is NP-hard. The website *Complexity results for scheduling problems* of the University of Osnabrück lists hundreds of cases. Look there before you claim that a problem is hard.

**The disjunctive graph.** Draw an arc for each fixed order (steps of a job), and an undecided pair of arcs for two steps on the same machine. A schedule is a choice of directions without a circle, and the makespan is the **longest path**. Only a swap on the critical path can improve it. All the best local search methods for the job shop, such as the tabu search of Nowicki and Smutnicki, use this fact.

**Edge finding.** How does CP deduce without branching? Suppose that three tasks must share a machine between times 0 and 10, and need 9 hours together. If task A cannot start before hour 4 and is placed first, the others cannot fit any more. So A must be last. Such reasoning over groups of tasks removes large parts of the search.

**Exact Johnson in code.**

```python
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
```

**What papers often miss.** Real factories have setup times that depend on the order (light colours before dark), machines that break, workers with different skills, and new orders every hour. **Rolling horizon** planning solves a window of the next days, fixes the first part, and moves on. **Rescheduling** needs a second goal, stability: a perfect new plan that moves every job makes everybody angry. Energy prices per hour and carbon limits are now common in **green scheduling**. All of these are good research directions, especially with real data.

::: challenge
Add setup times between product families to the job shop: 3 hours when the colour changes. In CP-SAT, use optional intervals or a circuit constraint per machine. Compare the makespan with a planner's rule of thumb (group the same colours).
:::

::: quiz
Q: You want the smallest average waiting time on one machine. Which rule is optimal?
+ Shortest job first
- Earliest due date first
- Longest job first
! Short jobs at the front keep the waiting of all others small.
Q: Why does a big-M model of a job shop solve slowly?
- It has too few variables
+ Its relaxation says almost nothing about the order of jobs
- Solvers do not accept big-M
! With fractional switches, all jobs can overlap.
Q: An activity has a slack of 3 weeks. What does it mean?
- It takes 3 weeks
+ It can be delayed by up to 3 weeks without delaying the project
- It can be left out
! Only activities with zero slack are critical.
:::

::: try
1. In the job shop, machine 2 is closed from hour 4 to hour 6. Add this as a fixed interval.
2. In the roster, ask for at least two free days in a row for everybody. Is this still possible?
3. Use Johnson's rule for these jobs: (3, 6), (5, 2), (1, 2), (6, 6), (7, 5).
:::

::: answer
```python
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
```
:::

::: papers
- S. M. Johnson (1954), *Optimal two- and three-stage production schedules with setup times included*, Naval Research Logistics Quarterly 1.
- E. Nowicki and C. Smutnicki (1996), *A Fast Taboo Search Algorithm for the Job Shop Problem*, Management Science 42(6).
- [OR-Tools CP-SAT documentation](https://developers.google.com/optimization/cp).
- Book: M. L. Pinedo, *Scheduling: Theory, Algorithms, and Systems* (Springer). The standard text.
:::
