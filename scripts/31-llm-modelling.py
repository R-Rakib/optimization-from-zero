# Chapter 31: Language Models as Modelling Assistants
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

# --- optional: needs an API key
# import anthropic
# 
# client = anthropic.Anthropic()  # reads the key from the environment
# prompt = """Write a Python function solve(data) with highspy. Return (cost, plan).
# First list sets, parameters, variables, objective and constraints in words.
# State every assumption. If something is missing in the text, ask instead of guessing.
# PROBLEM: ..."""
# answer = client.messages.create(
#     model="claude-sonnet-5-6",
#     max_tokens=3000,
#     messages=[{"role": "user", "content": prompt}],
# )
# print(answer.content[0].text)

import itertools
import highspy
import numpy as np

def make(kind):
    def solve(D):
        n, m = D["c"].shape
        h = highspy.Highs()
        h.silent()
        y = h.addBinaries(m)
        x = h.addVariables(n, m, lb=0)
        for i in range(n):
            h.addConstr(h.qsum(x[i, j] for j in range(m)) == 1)
        for j in range(m):
            h.addConstr(
                h.qsum(D["d"][i] * x[i, j] for i in range(n))
                <= (
                    D["cap"][j] * y[j]
                    if kind != "no link"
                    else float(D["cap"][j])
                )
            )
        (
            h.addConstr(h.qsum(y[j] for j in range(m)) == 2)
            if kind == "exactly two"
            else h.addConstr(h.qsum(y[j] for j in range(m)) >= 2)
        )
        h.minimize(
            h.qsum(D["f"][j] * y[j] for j in range(m))
            + h.qsum(
                (1.0 if kind == "forgot demand" else D["d"][i])
                * D["c"][i, j]
                * x[i, j]
                for i in range(n)
                for j in range(m)
            )
        )
        if "nfeasible" in h.modelStatusToString(h.getModelStatus()):
            return None, None
        return h.getObjectiveValue(), (
            np.array([h.val(y[j]) for j in range(m)]),
            np.array([[h.val(x[i, j]) for j in range(m)] for i in range(n)]),
        )

    return solve

def random_case(r, n=6, m=5):
    return {
        "c": r.uniform(1, 9, (n, m)).round(1),
        "d": r.integers(2, 9, n).astype(float),
        "cap": r.integers(12, 26, m).astype(float),
        "f": r.uniform(10, 60, m).round(0),
    }

def true_cost(D, y, x):
    return (
        D["f"] @ y + (D["d"][:, None] * D["c"] * x).sum()
    )  # written independently of the model

def brute(D):
    """Slow but simple: try all sets of depots, and solve the easy rest."""
    from scipy.optimize import linprog

    n, m = D["c"].shape
    best = np.inf
    for k in range(2, m + 1):
        for S in itertools.combinations(range(m), k):
            S = list(S)
            r = linprog(
                (D["d"][:, None] * D["c"][:, S]).ravel(),
                A_eq=np.kron(np.eye(n), np.ones(k)),
                b_eq=np.ones(n),
                A_ub=np.kron(D["d"][None], np.eye(k)).reshape(k, -1),
                b_ub=D["cap"][S],
            )
            if r.status == 0:
                best = min(best, r.fun + D["f"][S].sum())
    return best

def bench(solve, tries=25):
    r = np.random.default_rng(0)
    fails = {}

    def bad(name):
        fails[name] = fails.get(name, 0) + 1

    for _ in range(tries):
        D = random_case(r)
        v, plan = solve(D)
        ref = brute(D)
        if v is None:
            (ref < np.inf) and bad("says infeasible, but a plan exists")
            continue
        y, x = plan
        if abs(true_cost(D, y, x) - v) > 1e-4:
            bad("reported cost is not the real cost")
        if ((D["d"][:, None] * x).sum(0) > D["cap"] * y.round() + 1e-5).any():
            bad("a closed or full depot delivers")
        if abs(v - ref) > 1e-4:
            bad("differs from brute force")
        D2 = {**D, "cap": 2 * D["cap"]}
        v2 = solve(D2)[0]
        if v2 is not None and v2 > v + 1e-5:
            bad("more capacity makes it more expensive")
    return fails or "passed all tests"

for kind in ("correct", "no link", "exactly two", "forgot demand"):
    print(f"{kind:14} ->", bench(make(kind)))

import json

base = random_case(np.random.default_rng(3), 8, 5)
ALLOWED = {
    "close_depot": lambda D, j: D["cap"].__setitem__(j, 0.0),
    "scale_demand": lambda D, k: D.__setitem__("d", D["d"] * k),
    "scale_capacity": lambda D, k: D.__setitem__("cap", D["cap"] * k),
}

def what_if(message):
    """message: the JSON that the language model was asked to produce."""
    D = {k: v.copy() for k, v in base.items()}
    for step in json.loads(message):
        if step["action"] not in ALLOWED:
            return f"refused: '{step['action']}' is not an allowed action"
        ALLOWED[step["action"]](D, step["value"])
    v, p = make("correct")(D)
    return (
        "no feasible plan"
        if v is None
        else f"cost {v:.1f} ({v / make('correct')(base)[0] - 1:+.1%}), open depots {np.where(p[0] > .5)[0].tolist()}"
    )

print(
    "What if depot 0 closes?            ",
    what_if('[{"action": "close_depot", "value": 0}]'),
)
print(
    "And demand rises by 10%?           ",
    what_if(
        '[{"action": "close_depot", "value": 0}, {"action": "scale_demand", "value": 1.1}]'
    ),
)
print(
    "Just ignore the capacity, please.  ",
    what_if('[{"action": "remove_constraint", "value": "capacity"}]'),
)

import random

CAP = 100
rg = np.random.default_rng(0)
draw = lambda k, r: [
    np.clip(np.rint(45 * r.weibull(3, 400)), 1, 100).astype(int)
    for _ in range(k)
]
train, valid = draw(3, rg), draw(8, np.random.default_rng(77))
OPS = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": lambda a, b: a / (np.abs(b) + 1e-3),
    "max": np.maximum,
}
LEAF = ["r", "s", "t", ".5", "2"]

def grow(R, depth):
    return (
        R.choice(LEAF)
        if depth == 0 or R.random() < 0.25
        else (R.choice(list(OPS)), grow(R, depth - 1), grow(R, depth - 1))
    )

def ev(e, env):
    return (
        env[e]
        if isinstance(e, str)
        else OPS[e[0]](ev(e[1], env), ev(e[2], env))
    )

def mutate(e, R):
    return (
        grow(R, 2)
        if isinstance(e, str) or R.random() < 0.25
        else (
            e[0] if R.random() < 0.8 else R.choice(list(OPS)),
            mutate(e[1], R) if R.random() < 0.5 else e[1],
            mutate(e[2], R) if R.random() < 0.5 else e[2],
        )
    )

def pack(rule, items):
    free = np.full(len(items) + 1, float(CAP))
    used = 1
    for s in items:
        r = free[: used + 1]
        score = np.where(
            r >= s,
            np.nan_to_num(
                np.broadcast_to(rule(r / CAP, s / CAP), r.shape),
                nan=-1e9,
                posinf=1e9,
                neginf=-1e9,
            ),
            -np.inf,
        )
        k = int(score.argmax())
        free[k] -= s
        used += k == used
    return (free < CAP).sum()

waste = lambda rule, S: float(
    np.mean([pack(rule, it) / np.ceil(it.sum() / CAP) - 1 for it in S])
)
as_rule = lambda e: (
    lambda r, s: ev(
        e,
        {
            "r": r,
            "s": np.full_like(r, s),
            "t": r - s,
            ".5": np.full_like(r, 0.5),
            "2": np.full_like(r, 2.0),
        },
    )
    * 1.0
)
R = random.Random(1)
pop = [(waste(as_rule(e), train), e) for e in [grow(R, 3) for _ in range(40)]]
for g in range(25):
    pop.sort(key=lambda p: p[0])
    pop = pop[:12]
    kids = [mutate(R.choice(pop)[1], R) for _ in range(28)]
    pop += [(waste(as_rule(k), train), k) for k in kids]
v, best = min(pop, key=lambda p: p[0])
show = lambda e: (
    e if isinstance(e, str) else f"({show(e[1])} {e[0]} {show(e[2])})"
)
print("rules on new data, extra bins above the lower bound:")
print(
    f"  first fit   {waste(lambda r, s: -np.arange(len(r)) * 1.0, valid):.2%}"
)
print(f"  best fit    {waste(lambda r, s: s - r, valid):.2%}")
print(
    f"  evolved     {waste(as_rule(best), valid):.2%}   formula: {show(best)[:90]}"
)

uni = [np.random.default_rng(k).integers(5, 70, 400) for k in range(8)]
print(
    f"uniform sizes: first fit {waste(lambda r, s: -np.arange(len(r)) * 1.0, uni):.2%}   best fit {waste(lambda r, s: s - r, uni):.2%}   evolved {waste(as_rule(best), uni):.2%}"
)
