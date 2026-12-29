---
title: Learning to Optimise, Neural Networks Meet Solvers
part: 5
time: 70 min
lead: A company solves nearly the same routing problem every morning. Why begin from zero each time? Machine learning can remember what good solutions look like.
goals: Train a neural network to build routes; Use a graph neural network to guide a solver; Train an inventory policy through a simulator; Judge the claims of papers in this field
---
## Three ways to use learning

| Way | What the network does | Guarantee? |
|---|---|---|
| **End to end** | builds the solution itself | none |
| **Guide a solver** | says where to search first | the solver keeps it |
| **Learn a policy** | decides over time (stock, dispatch) | test by simulation |

The key idea is **amortisation**. Training is expensive and happens once. Afterwards, each new instance costs milliseconds. This pays only if you solve **many similar** instances.

::: story The taxi driver
A map calculates each route from zero. An old taxi driver looks at two addresses and knows the way, because she has driven 50,000 trips. In her own city she is as good as the map, and faster. Bring her to another city, and she is lost. Neural solvers are taxi drivers.
:::

## A network that builds tours

A tour is built city by city. At each step the network looks at the remaining cities and gives each a probability. The training uses **reinforcement learning**: make a tour, measure its length, and make the choices of short tours more probable. No optimal solutions are needed. This is the line of Bello (2016) and of the attention model of Kool and colleagues (2019).

Our network is a small transformer encoder with a pointer. It trains in a minute or two on a normal computer.

```python
import time
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(4)

class Tour(nn.Module):
    def __init__(self, d=64, heads=4, layers=2):
        super().__init__()
        self.inp = nn.Linear(2, d)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d,
                heads,
                2 * d,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            ),
            layers,
            enable_nested_tensor=False,
        )
        self.q, self.k = nn.Linear(3 * d, d), nn.Linear(d, d)
        self.near = nn.Parameter(torch.tensor(3.0))

    def forward(self, P, start, greedy=False):
        """P: batch x n x 2; start: first city of each tour. Returns the length and the log-probability of each tour."""
        B, n, _ = P.shape
        H = self.enc(self.inp(P))
        K = self.k(H)
        mean = H.mean(1)
        D = torch.cdist(P, P)
        r = torch.arange(B)
        cur = start
        seen = torch.zeros(B, n, dtype=torch.bool)
        seen[r, cur] = True
        logp, L = torch.zeros(B), torch.zeros(B)
        for _ in range(n - 1):
            ctx = self.q(torch.cat([mean, H[r, start], H[r, cur]], 1))
            score = (
                8
                * torch.tanh(
                    (K @ ctx[:, :, None])[:, :, 0] / K.shape[2] ** 0.5
                )
                - self.near * n**0.5 * D[r, cur]
            )
            p = torch.log_softmax(score.masked_fill(seen, -1e9), 1)
            nxt = (
                p.argmax(1) if greedy else torch.multinomial(p.exp(), 1)[:, 0]
            )
            logp = logp + p[r, nxt]
            L = L + D[r, cur, nxt]
            cur = nxt
            seen = seen.clone()
            seen[r, cur] = True
        return L + D[r, cur, start], logp

def train(n=15, steps=600, batch=64, starts=8):
    net = Tour()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for s in range(steps):
        P = torch.rand(batch, n, 2).repeat_interleave(starts, 0)
        L, lp = net(P, torch.randint(n, (len(P),)))
        A = L.view(batch, starts)
        adv = (
            A - A.mean(1, keepdim=True)
        ).flatten()  # compare tours of the same instance with each other
        loss = (adv.detach() * lp).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if s % 150 == 0 or s == steps - 1:
            print(f"step {s:4}   mean length {L.mean().item():.3f}")
    return net

net = train()
```

::: lines
near * D || A starting hint: close cities are usually good. The network learns how much to trust it.
seen || Cities that were visited get probability zero. So every tour is valid by construction.
adv || Each instance gets 8 tours. A tour that is better than the average of its brothers is reinforced.
argmax or multinomial || In training we try things. In use we take the most probable city.
:::

Now an honest test, with the optimum from dynamic programming and with simple competitors.

```python
def held_karp(D):
    n = len(D)
    C = np.full((1 << (n - 1), n - 1), np.inf)
    C[1 << np.arange(n - 1), np.arange(n - 1)] = D[0, 1:]
    for m in range(1, 1 << (n - 1)):
        on = [j for j in range(n - 1) if m >> j & 1]
        if len(on) > 1:
            for j in on:
                C[m, j] = (C[m ^ (1 << j), on] + D[1:, 1:][on, j]).min()
    return (C[-1] + D[1:, 0]).min()

def greedy_nn(D, s=0):
    t, left = [s], set(range(len(D))) - {s}
    while left:
        c = min(left, key=lambda j: D[t[-1], j])
        t.append(c)
        left.remove(c)
    return t

def two_opt(t, D):
    n, go = len(t), True
    while go:
        go = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                if (
                    D[t[i - 1], t[j]] + D[t[i], t[(j + 1) % n]]
                    < D[t[i - 1], t[i]] + D[t[j], t[(j + 1) % n]] - 1e-9
                ):
                    t[i : j + 1] = t[i : j + 1][::-1]
                    go = True
    return t

ln = lambda t, D: sum(D[t[i - 1], t[i]] for i in range(len(t)))

def test(n, k, opt=True):
    P = torch.rand(k, n, 2, generator=torch.Generator().manual_seed(5))
    DD = torch.cdist(P, P).double().numpy()
    out = {}
    with torch.no_grad():
        a = torch.stack(
            [net(P, torch.full((k,), s), True)[0] for s in range(n)]
        ).numpy()
    out["network, one tour"], out["network, best of all starts"] = a[
        0
    ], a.min(0)
    out["nearest neighbour"] = np.array([ln(greedy_nn(d), d) for d in DD])
    out["nearest neighbour, all starts"] = np.array(
        [min(ln(greedy_nn(d, s), d) for s in range(n)) for d in DD]
    )
    out["nearest neighbour + 2-opt, all starts"] = np.array(
        [
            min(ln(two_opt(greedy_nn(d, s), d), d) for s in range(n))
            for d in DD
        ]
    )
    best = (
        np.array([held_karp(d) for d in DD])
        if opt
        else out["nearest neighbour + 2-opt, all starts"]
    )
    return {m: f"{v.mean() / best.mean() - 1:+.1%}" for m, v in out.items()}

a, b = test(12, 40), test(50, 40, False)
print(
    "cities                                    12 (against optimum)   50 (against 2-opt)"
)
for m in a:
    print(f"{m:40} {a[m]:>10} {b[m]:>22}")
```

Compare line by line. The network beats the nearest neighbour, which has the same "one look" character. But a few lines of 2-opt from the 1950s beat the network. On 50 cities, more than it has ever seen, its quality drops. Larger models from the literature do much better than ours, and the pattern remains: the best classical solvers are very strong, and **generalisation** to other sizes and other maps is the open problem. A survey of neural routing solvers by Ba and colleagues (2026) discusses exactly this.

## A graph neural network that helps a solver

The second way is less spectacular and more useful. The network only gives a **hint**, and the solver does the work.

A location problem is a graph with two kinds of nodes: customers and sites. A **graph neural network** (GNN) passes messages along the edges: each customer tells the sites how far and how hungry it is, the sites answer, and so on. After some rounds every site knows its neighbourhood. We train it with 500 solved small instances to answer one question: "is this site open in the optimal plan?"

```python
import highspy

def instance(r, n=30, m=20):
    P, S = r.uniform(0, 1, (n, 2)), r.uniform(0, 1, (m, 2))
    d = r.integers(5, 25, n).astype(float)
    return (
        np.linalg.norm(P[:, None] - S[None], axis=2) * d[:, None],
        r.uniform(8, 25, m),
        d,
    )

def solve(c, f, allowed=None, sec=60.0):
    n, m = c.shape
    J = list(range(m)) if allowed is None else list(allowed)
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("time_limit", sec)
    y = {j: h.addBinary() for j in J}
    x = {(i, j): h.addVariable(lb=0) for i in range(n) for j in J}
    for i in range(n):
        h.addConstr(h.qsum(x[i, j] for j in J) == 1)
        [h.addConstr(1 * x[i, j] <= y[j]) for j in J]
    h.minimize(
        h.qsum(float(f[j]) * v for j, v in y.items())
        + h.qsum(float(c[k]) * v for k, v in x.items())
    )
    return h.getObjectiveValue(), np.array(
        [float(j in y and h.val(y[j]) > 0.5) for j in range(m)]
    )

class GNN(nn.Module):
    def __init__(self, d=48, rounds=3):
        super().__init__()
        mlp = lambda i, o: nn.Sequential(
            nn.Linear(i, d), nn.ReLU(), nn.Linear(d, o)
        )
        self.c0, self.s0 = mlp(1, d), mlp(1, d)
        self.up, self.down = nn.ModuleList(
            [mlp(2 * d + 1, d) for _ in range(rounds)]
        ), nn.ModuleList([mlp(2 * d + 1, d) for _ in range(rounds)])
        self.out = mlp(d, 1)

    def forward(self, c, f, dem):
        e = c / dem[:, None]
        w = torch.softmax(-8 * e, 1)[..., None]
        w2 = torch.softmax(-8 * e, 0)[..., None]
        n, m = c.shape
        C, S = self.c0(dem[:, None] / 15), self.s0(f[:, None] / 15)
        E = e[..., None]
        for a, b in zip(self.up, self.down):
            S = S + (
                w2
                * a(
                    torch.cat(
                        [
                            C[:, None].expand(n, m, -1),
                            S[None].expand(n, m, -1),
                            E,
                        ],
                        2,
                    )
                )
            ).sum(0)
            C = C + (
                w
                * b(
                    torch.cat(
                        [
                            C[:, None].expand(n, m, -1),
                            S[None].expand(n, m, -1),
                            E,
                        ],
                        2,
                    )
                )
            ).sum(1)
        return self.out(S)[:, 0]

r = np.random.default_rng(0)
T = lambda *a: [torch.tensor(v, dtype=torch.float32) for v in a]
data = []
for _ in range(500):
    c, f, d = instance(r)
    data.append(T(c, f, d, solve(c, f)[1]))
gnn = GNN()
opt = torch.optim.Adam(gnn.parameters(), 2e-3)
order = np.random.default_rng(1)
for ep in range(12):
    for b in np.array_split(order.permutation(500), 50):
        loss = sum(
            nn.functional.binary_cross_entropy_with_logits(gnn(c, f, d), y)
            for c, f, d, y in (data[i] for i in b)
        ) / len(b)
        opt.zero_grad()
        loss.backward()
        opt.step()
r2 = np.random.default_rng(999)
hit = []
big = []
for _ in range(60):
    c, f, d = instance(r2)
    y = solve(c, f)[1]
    s = torch.sigmoid(gnn(*T(c, f, d))).detach().numpy()
    hit.append(((s > 0.5) == y).mean())
print(
    f"correct open/closed decisions on new small instances: {np.mean(hit):.1%}  (always 'closed' would give {1 - np.mean([z[3].mean() for z in data]):.1%})"
)
for _ in range(6):  # four times larger than anything in training
    c, f, d = instance(r2, 120, 80)
    f = f * 1.0
    s = gnn(*T(c, f, d)).detach().numpy()
    keep = np.argsort(-s)[:40]
    cheap = np.argsort(f)[:40]
    t0 = time.perf_counter()
    full = solve(c, f)[0]
    t1 = time.perf_counter()
    part = solve(c, f, keep)[0]
    t2 = time.perf_counter()
    big.append(
        (
            part / full - 1,
            solve(c, f, cheap)[0] / full - 1,
            (t1 - t0) / (t2 - t1),
        )
    )
b = np.mean(big, 0)
print(
    f"large instances, solver sees only half of the sites:  chosen by the GNN {b[0]:+.2%} cost,  chosen by lowest price {b[1]:+.2%};  time saved: factor {b[2]:.1f}"
)
```

The same idea appears in many forms: learned **branching** (Gasse and colleagues, 2019), learned choice of **cuts**, **warm starts**, and *predict and search* methods, in which the network fixes a part of the variables. In all of them the solver still checks feasibility, and often still gives a bound.

## Going deeper: a policy trained through the simulator

Inventory with a delivery time and lost sales is difficult: the best policy depends on everything in the pipeline, and dynamic programming explodes. Reinforcement learning can do it, but Chapter 17 showed how slowly it learns.

For inventory there is a much better way. The simulator consists of simple operations: plus, minus, maximum. We can **differentiate through it**, exactly as through a neural network. Demand comes from outside, and does not depend on our orders. So past demand can be replayed with new decisions. This is called hindsight differentiable policy optimisation, or direct backpropagation (Madeka and colleagues, 2022; Alvo and colleagues, 2023).

```python cap="The network learns to look at the whole pipeline"
import matplotlib.pyplot as plt

LEAD, HOLD, LOST = 4, 1.0, 9.0

def run(policy, dem):
    """dem: paths x days. Returns the average daily cost of each path. Everything is differentiable."""
    B, Tn = dem.shape
    inv = torch.full((B,), 12.0)
    pipe = torch.full((B, LEAD), 5.0)
    cost = 0.0
    for t in range(Tn):
        q = policy(inv, pipe)
        inv = inv + pipe[:, 0]
        d = dem[:, t]
        day = HOLD * torch.relu(inv - d) + LOST * torch.relu(d - inv)
        inv = torch.relu(inv - d)
        pipe = torch.cat([pipe[:, 1:], q[:, None]], 1)
        if t >= 20:
            cost = cost + day
    return cost / (Tn - 20)

g = torch.Generator().manual_seed(1)
demand = lambda B, Tn: torch.poisson(torch.full((B, Tn), 5.0), generator=g)
test_d = demand(4000, 220)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(LEAD + 1, 32),
            nn.ELU(),
            nn.Linear(32, 32),
            nn.ELU(),
            nn.Linear(32, 1),
        )

    def forward(self, inv, pipe):
        return 5 * nn.functional.softplus(
            self.f(torch.cat([inv[:, None], pipe], 1) / 5)[:, 0]
        )

torch.manual_seed(0)
pol = Net()
opt = torch.optim.Adam(pol.parameters(), 5e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 500)
hist = []
for s in range(500):
    loss = run(pol, demand(256, 60)).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
    opt.step()
    sch.step()
    hist.append(loss.item())
with torch.no_grad():
    base = {
        S: run(lambda i, p: torch.relu(S - i - p.sum(1)), test_d)
        .mean()
        .item()
        for S in range(18, 40)
    }
    S = min(base, key=base.get)
    capped = {
        (S_, c): run(
            lambda i, p: torch.clamp(torch.relu(S_ - i - p.sum(1)), max=c),
            test_d[:1500],
        )
        .mean()
        .item()
        for S_ in range(S - 3, S + 12, 1)
        for c in (5, 5.5, 6, 7, 8)
    }
    kc = min(capped, key=capped.get)
    net_c = run(pol, test_d).mean().item()
    rnd = run(lambda i, p: pol(i, p).round(), test_d).mean().item()
    const = min(
        run(lambda i, p: torch.full_like(i, q), test_d).mean().item()
        for q in (4, 4.25, 4.5, 4.75)
    )
    cap_c = (
        run(
            lambda i, p: torch.clamp(
                torch.relu(kc[0] - i - p.sum(1)), max=kc[1]
            ),
            test_d,
        )
        .mean()
        .item()
    )
plt.plot(hist, lw=1)
plt.axhline(base[S], ls="--", color="C1", label="best base-stock policy")
plt.xlabel("Training step")
plt.ylabel("Cost per day")
plt.legend()
plt.show()
print(
    f"constant order {const:.3f}   best base-stock (S = {S}) {base[S]:.3f}   capped base-stock {kc} {cap_c:.3f}   network {net_c:.3f}   network, whole units {rnd:.3f}"
)
```

Look at the third competitor. The **capped base-stock** policy is a simple rule with two numbers from recent theory (Xin, 2021): fill up to $S$, but never order more than a cap. It comes close to the network, and everybody can understand it. A good study asks after each success of a neural policy: is there a simple rule that explains it?

**What reviewers want to see now.**

1. Strong classical baselines (LKH, HGS, OR-Tools, Gurobi), with the same time limit, and the hardware of both named.
2. Training time reported. Two weeks on eight GPUs are not free.
3. Tests on other sizes, other distributions and public benchmark instances.
4. Several training seeds.
5. Feasibility: how often is the answer not valid?

**Foundation models for optimisation.** Recent work trains one network for many routing variants at once, or for general MILPs. Follow the topic, but check each claim against the list above.

::: challenge
Replace the hand-made destroy operator in the ALNS of Chapter 14 with a learned one: a small network scores each customer ("how much would removing it help?"), trained on logs of your own ALNS runs. Compare at equal **time**, not at equal iterations.
:::

::: quiz
Q: When does learning to optimise pay off?
- For one very difficult instance
+ For many similar instances that come again and again
- When no data exist
! The training cost must be shared by many uses.
Q: What is the advantage of a network that only guides a solver?
+ The solver still guarantees valid solutions, and often a bound
- It needs no training
- It is always optimal
! A wrong hint costs time or a little quality, never validity.
Q: Why can we backpropagate through an inventory simulator?
- Demand depends on our orders
+ It consists of simple differentiable steps, and demand comes from outside
- Because the cost is linear
! The same demand can be replayed with a changed policy.
:::

::: try
1. Remove the hint `near * D` from the network. How many more steps does it need?
2. In the GNN example, let the solver see 25% and 75% of the sites.
3. Raise LOST from 9 to 39. Which policy gains most from the network?
:::

::: answer
```python
for share in (0.25, 0.5, 0.75):
    g_ = []
    for s_ in range(5):
        c, f, d = instance(np.random.default_rng(500 + s_), 120, 80)
        s = gnn(*T(c, f, d)).detach().numpy()
        g_.append(
            solve(c, f, np.argsort(-s)[: int(80 * share)])[0] / solve(c, f)[0]
            - 1
        )
    print(f"solver sees {share:.0%} of the sites: {np.mean(g_):+.2%} cost")
```
:::

::: papers
- W. Kool, H. van Hoof and M. Welling (2019), [*Attention, Learn to Solve Routing Problems!*](https://arxiv.org/abs/1803.08475), ICLR.
- M. Gasse et al. (2019), [*Exact Combinatorial Optimization with Graph Convolutional Neural Networks*](https://arxiv.org/abs/1906.01629), NeurIPS.
- Y. Bengio, A. Lodi and A. Prouvost (2021), [*Machine Learning for Combinatorial Optimization: a Methodological Tour d'Horizon*](https://arxiv.org/abs/1811.06128), EJOR 290(2).
- [*Survey on Neural Routing Solvers*](https://arxiv.org/abs/2602.21761) (2026), and Wu et al. (2024), [*Neural Combinatorial Optimization Algorithms for Solving Vehicle Routing Problems*](https://arxiv.org/abs/2406.00415).
:::
