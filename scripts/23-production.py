# Chapter 23: Production Planning and Lot Sizing
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import highspy
import numpy as np
import matplotlib.pyplot as plt

dem = np.array(
    [820, 760, 900, 1150, 1500, 1900, 2150, 1850, 1300, 950, 800, 780.0]
)
T = range(12)

def aggregate(hire_cost=900.0, fire_cost=1500.0, whole=True):
    h = highspy.Highs()
    h.silent()
    kind = (
        highspy.HighsVarType.kInteger
        if whole
        else highspy.HighsVarType.kContinuous
    )
    W, H, F = [[h.addVariable(lb=0, type=kind) for _ in T] for _ in range(3)]
    P, O, S = [[h.addVariable(lb=0) for _ in T] for _ in range(3)]
    for t in T:
        h.addConstr(
            1 * W[t] == (W[t - 1] if t else 30) + H[t] - F[t]
        )  # workers
        h.addConstr(P[t] <= 40 * W[t])
        h.addConstr(O[t] <= 10 * W[t])  # regular time and overtime
        h.addConstr(
            (S[t - 1] if t else 100) + P[t] + O[t] - S[t] == dem[t]
        )  # stock
    h.addConstr(1 * S[11] >= 100)
    h.minimize(
        h.qsum(
            600 * W[t]
            + hire_cost * H[t]
            + fire_cost * F[t]
            + 4 * P[t]
            + 13 * O[t]
            + 3 * S[t]
            for t in T
        )
    )
    g = lambda v: np.array([h.val(q) for q in v])
    return h.getObjectiveValue(), g(W), g(P), g(O), g(S)

c, W, P, O, S = aggregate()
plt.bar(T, P, label="regular")
plt.bar(T, O, bottom=P, label="overtime")
plt.plot(T, dem, "o-", color="black", label="demand")
plt.plot(T, S, "s--", color="C3", label="stock")
plt.xlabel("Month")
plt.legend(ncol=2)
plt.show()
print("workers per month:", W.astype(int).tolist(), " cost", round(c))
print(
    "if hiring and firing cost three times as much:",
    aggregate(2700.0, 4500.0)[1].astype(int).tolist(),
)

bom = {
    "bike": [("frame", 1), ("wheel", 2)],
    "wheel": [("rim", 1), ("spoke", 36)],
    "frame": [("tube", 5)],
}
lead = {"bike": 1, "wheel": 1, "frame": 2, "rim": 3, "spoke": 1, "tube": 2}
stock = {"wheel": 30, "spoke": 500, "frame": 10}
lot = {"spoke": 1000, "tube": 100}

def mrp(product, need, weeks=9):
    gross = {k: np.zeros(weeks) for k in lead}
    gross[product][:] = need
    order = ["bike", "frame", "wheel", "rim", "spoke", "tube"]
    plan = {}
    for item in order:  # parents before children
        have = stock.get(item, 0)
        rel = np.zeros(weeks)
        for t in range(weeks):
            net = gross[item][t] - have
            if net > 0:
                q = np.ceil(net / lot.get(item, 1)) * lot.get(item, 1)
                start = t - lead[item]
                have += q
                if start < 0:
                    print(
                        f"  too late: {item} for week {t + 1} should have been started {-start} week(s) before the plan begins"
                    )
                else:
                    rel[start] += q
            have -= gross[item][t]
        plan[item] = rel
        for child, k in bom.get(item, []):
            gross[child] += k * rel
    return plan

for k, v in mrp("bike", [0, 0, 0, 0, 0, 0, 0, 40, 25]).items():
    print(f"{k:6}", v.astype(int))

def data(N=6, T=12, seed=1, tight=1.15):
    r = np.random.default_rng(seed)
    d = r.integers(20, 120, (N, T)).astype(float)
    d[r.random((N, T)) < 0.2] = 0
    f = r.integers(150, 500, N).astype(float)
    hc = r.uniform(0.5, 2, N).round(2)
    b = r.integers(8, 25, N).astype(float)
    C = (
        d.sum(0).cumsum() / np.arange(1, T + 1)
    ).max() * tight + b.sum() * 0.5
    return d, f, hc, b, float(round(C))

def clsp(kind, inst, relax=False, seconds=15.0):
    d, f, hc, b, C = inst
    N, T = d.shape
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", seconds)
    h.setOptionValue("solve_relaxation", relax)
    y = h.addBinaries(N, T)
    if kind == "location":
        w = {
            (i, t, k): h.addVariable(lb=0)
            for i in range(N)
            for k in range(T)
            if d[i, k] > 0
            for t in range(k + 1)
        }
        for i in range(N):
            for k in range(T):
                if d[i, k] > 0:
                    h.addConstr(h.qsum(w[i, t, k] for t in range(k + 1)) == 1)
                    [
                        h.addConstr(1 * w[i, t, k] <= y[i, t])
                        for t in range(k + 1)
                    ]
        use = lambda t: h.qsum(
            d[i, k] * v for (i, u, k), v in w.items() if u == t
        )
        hold = h.qsum(
            hc[i] * (k - t) * d[i, k] * v for (i, t, k), v in w.items()
        )
    else:
        x, s = h.addVariables(N, T, lb=0), h.addVariables(N, T, lb=0)
        for i in range(N):
            for t in range(T):
                h.addConstr(
                    (s[i, t - 1] if t else 0) + x[i, t] - s[i, t] == d[i, t]
                )
                h.addConstr(1 * x[i, t] <= float(d[i, t:].sum()) * y[i, t])
        use = lambda t: h.qsum(x[i, t] for i in range(N))
        hold = h.qsum(hc[i] * s[i, t] for i in range(N) for t in range(T))
    for t in range(T):
        h.addConstr(use(t) + h.qsum(b[i] * y[i, t] for i in range(N)) <= C)
    h.minimize(
        h.qsum(f[i] * y[i, t] for i in range(N) for t in range(T)) + hold
    )
    q = h.getInfo()
    return (
        h.getObjectiveValue(),
        q.mip_gap,
        q.mip_node_count,
        np.array(
            [[round(h.val(y[i, t])) for t in range(T)] for i in range(N)]
        ),
    )

inst = data()
opt = clsp("location", inst, seconds=30.0)[0]
for k in ("standard", "location"):
    lp = clsp(k, inst, True)[0]
    v, g, nodes, _ = clsp(k, inst)
    print(
        f"{k:9} LP bound {lp:7.0f} ({1 - lp / opt:.0%} below the optimum)   best plan {v:6.0f}   remaining gap {g:.2%}   nodes {nodes}"
    )

def rolling(H, weeks=30, reps=6, noise=0.25, N=4):
    out = []
    for q in range(reps):
        d, f, hc, b, C = data(N, weeks + 12, seed=50 + q, tight=1.5)
        r = np.random.default_rng(q)
        real = np.maximum(0, d * (1 + r.normal(0, noise, d.shape))).round()
        st, cost, late = np.zeros(N), 0.0, 0.0
        for t in range(weeks):
            h = highspy.Highs()
            h.silent()
            h.setOptionValue("mip_rel_gap", 0.005)
            h.setOptionValue("time_limit", 2.0)
            y, x, s, u = (
                h.addBinaries(N, H),
                h.addVariables(N, H, lb=0),
                h.addVariables(N, H, lb=0),
                h.addVariables(N, H, lb=0),
            )
            fc = np.c_[real[:, t], d[:, t + 1 : t + H]]
            for i in range(N):
                for k in range(H):
                    h.addConstr(
                        (s[i, k - 1] - u[i, k - 1] if k else float(st[i]))
                        + x[i, k]
                        - s[i, k]
                        + u[i, k]
                        == float(fc[i, k])
                    )
                    h.addConstr(
                        1 * x[i, k]
                        <= float(fc[i].sum() + max(0, -st[i]) + 1) * y[i, k]
                    )
            for k in range(H):
                h.addConstr(
                    h.qsum(x[i, k] + b[i] * y[i, k] for i in range(N)) <= C
                )
            h.minimize(
                h.qsum(
                    f[i] * y[i, k] + hc[i] * s[i, k] + 30 * u[i, k]
                    for i in range(N)
                    for k in range(H)
                )
            )
            on = np.array([round(h.val(y[i, 0])) for i in range(N)])
            st = (
                st + np.array([h.val(x[i, 0]) for i in range(N)]) - real[:, t]
            )
            cost += (
                f @ on
                + hc @ np.maximum(st, 0)
                + 30 * np.maximum(-st, 0).sum()
            )
            late += np.maximum(-st, 0).sum()
        out.append(cost / weeks)
    return np.mean(out)

for H in (1, 2, 4, 8):
    print(
        f"looking {H} week(s) ahead: average cost per week {rolling(H):7.1f}"
    )

def relax_fix(inst, block=4, seconds=4.0):
    d, f, hc, b, C = inst
    N, T = d.shape
    done = {}
    I = highspy.HighsVarType

    def solve(free, relaxed, start):
        h = highspy.Highs()
        h.silent()
        h.setOptionValue("time_limit", seconds)
        h.setOptionValue("mip_rel_gap", 1e-3)
        y = {
            (i, t): h.addVariable(
                lb=(
                    0
                    if (i, t) in free or (i, t) in relaxed
                    else float(start[i, t])
                ),
                ub=(
                    1
                    if (i, t) in free or (i, t) in relaxed
                    else float(start[i, t])
                ),
                type=I.kContinuous if (i, t) in relaxed else I.kInteger,
            )
            for i in range(N)
            for t in range(T)
        }
        w = {
            (i, t, k): h.addVariable(lb=0)
            for i in range(N)
            for k in range(T)
            if d[i, k] > 0
            for t in range(k + 1)
        }
        miss = {
            (i, k): h.addVariable(lb=0)
            for i in range(N)
            for k in range(T)
            if d[i, k] > 0
        }
        for i, k in miss:
            h.addConstr(
                h.qsum(w[i, t, k] for t in range(k + 1)) + miss[i, k] == 1
            )
            [h.addConstr(1 * w[i, t, k] <= y[i, t]) for t in range(k + 1)]
        for t in range(T):
            h.addConstr(
                h.qsum(d[i, k] * v for (i, u, k), v in w.items() if u == t)
                + h.qsum(b[i] * y[i, t] for i in range(N))
                <= C
            )
        h.minimize(
            h.qsum(f[i] * y[i, t] for i, t in y)
            + h.qsum(
                hc[i] * (k - t) * d[i, k] * v for (i, t, k), v in w.items()
            )
            + h.qsum(200 * d[i, k] * v for (i, k), v in miss.items())
        )
        return h.getObjectiveValue(), {
            q: round(h.val(v)) for q, v in y.items()
        }

    for a in range(0, T, block):
        blk = {(i, t) for i in range(N) for t in range(a, min(T, a + block))}
        v, y = solve(
            blk, {(i, t) for i in range(N) for t in range(a + block, T)}, done
        )
        done.update({q: y[q] for q in blk})
    first = v
    r = np.random.default_rng(0)
    for _ in range(12):
        p = r.choice(N, 3, replace=False)
        v2, y2 = solve(
            {(int(i), t) for i in p for t in range(T)}, set(), done
        )
        done, v = (y2, v2) if v2 < v - 1e-6 else (done, v)
    return first, v

big = data(20, 24, seed=3, tight=1.08)
lp = clsp("location", big, True)[0]
a, z = relax_fix(big)
print(
    f"LP bound {lp:.0f};  relax and fix {a:.0f} ({a / lp - 1:.1%});  + fix and optimise {z:.0f} ({z / lp - 1:.1%})"
)
v, g, _, _ = clsp("location", big, seconds=30.0)
print(f"solver alone, 30 s: {v:.0f} ({v / lp - 1:.1%})")

urgent = mrp("bike", [0, 0, 0, 40, 0, 0, 0, 0, 25])
long = data(6, 20, seed=2)
for k in ("standard", "location"):
    lp = clsp(k, long, True)[0]
    v, g, nd, _ = clsp(k, long, seconds=10.0)
    print(
        f"{k:9} LP bound {lp:7.0f}   best plan {v:7.0f}   gap {g:.2%}   nodes {nd}"
    )
