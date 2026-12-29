# Chapter 7: Networks, Paths, Flows and Assignments
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import heapq

roads = {
    "Port": {"A": 4, "B": 2},
    "A": {"C": 5, "D": 10},
    "B": {"A": 1, "D": 8, "E": 10},
    "C": {"Factory": 9},
    "D": {"Factory": 3, "E": 2},
    "E": {"Factory": 5},
    "Factory": {},
}

def dijkstra(roads, start):
    time_to, before = {start: 0}, {}
    front, done = [(0, start)], set()
    while front:
        t, node = heapq.heappop(front)  # the next place to get wet
        if node in done:
            continue
        done.add(node)
        for nxt, length in roads[node].items():
            if t + length < time_to.get(nxt, float("inf")):
                time_to[nxt], before[nxt] = t + length, node
                heapq.heappush(front, (t + length, nxt))
    return time_to, before

time_to, before = dijkstra(roads, "Port")
path = ["Factory"]
while path[-1] != "Port":
    path.append(before[path[-1]])
print("time", time_to["Factory"], " way", " -> ".join(reversed(path)))

import networkx as nx
import matplotlib.pyplot as plt

G = nx.DiGraph()
G.add_weighted_edges_from(
    [
        ("s", "a", 16),
        ("s", "b", 13),
        ("a", "c", 12),
        ("b", "a", 4),
        ("b", "d", 14),
        ("c", "b", 9),
        ("c", "t", 20),
        ("d", "c", 7),
        ("d", "t", 4),
    ],
    weight="capacity",
)
value, flow = nx.maximum_flow(G, "s", "t")
cut_value, (S, T_) = nx.minimum_cut(G, "s", "t")
pos = {
    "s": (0, 1),
    "a": (1, 2),
    "b": (1, 0),
    "c": (2, 2),
    "d": (2, 0),
    "t": (3, 1),
}
crossing = [(u, v) for u, v in G.edges if u in S and v in T_]
fig, ax = plt.subplots(figsize=(6.4, 3))
nx.draw_networkx_nodes(
    G,
    pos,
    node_color=["#1f5fa8" if n in S else "#d9480f" for n in G],
    node_size=650,
    ax=ax,
)
nx.draw_networkx_labels(G, pos, font_color="white", ax=ax)
nx.draw_networkx_edges(
    G,
    pos,
    edgelist=[e for e in G.edges if e not in crossing],
    node_size=650,
    ax=ax,
)
nx.draw_networkx_edges(
    G,
    pos,
    edgelist=crossing,
    style="dashed",
    edge_color="#b3185a",
    width=2.5,
    node_size=650,
    ax=ax,
)
nx.draw_networkx_edge_labels(
    G,
    pos,
    {(u, v): f"{flow[u][v]}/{G[u][v]['capacity']}" for u, v in G.edges},
    ax=ax,
)
ax.axis("off")
plt.show()
print(
    "maximum flow",
    value,
    "= minimum cut",
    cut_value,
    " bottleneck arcs",
    crossing,
)

import numpy as np
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(3)
cost = rng.integers(10, 99, (5, 5))
print(cost)
who, tour = linear_sum_assignment(cost)
print(
    "best:",
    {f"driver {i + 1}": f"tour {j + 1}" for i, j in zip(who, tour)},
    " cost",
    cost[who, tour].sum(),
)
greedy, free = 0, set(range(5))
for i in range(5):
    j = min(free, key=lambda k: cost[i, k])
    greedy += cost[i, j]
    free.remove(j)
print("each driver in turn takes the cheapest free tour:", greedy)

import highspy

def flow_model(arcs, balance):
    h = highspy.Highs()
    h.silent()
    x = {k: h.addVariable(lb=0, ub=float(u)) for k, (c, u) in arcs.items()}
    for n, b in balance.items():
        h.addConstr(
            h.qsum(v for (i, j), v in x.items() if i == n)
            - h.qsum(v for (i, j), v in x.items() if j == n)
            == float(b)
        )
    h.minimize(h.qsum(arcs[k][0] * v for k, v in x.items()))
    return h.getObjectiveValue(), {
        k: round(h.val(v)) for k, v in x.items() if h.val(v) > 1e-6
    }

need, price = [60, 90, 150, 70], [10, 14, 19, 12]
arcs, balance = {}, {"buy": sum([60, 90, 150, 70])}
for t in range(4):
    arcs["buy", f"week {t + 1}"] = (price[t], 120)  # at most 120 per week
    if t < 3:
        arcs[f"week {t + 1}", f"week {t + 2}"] = (
            2,
            80,
        )  # store: 2 taka per week, space for 80
    balance[f"week {t + 1}"] = -need[t]
total, plan = flow_model(arcs, balance)
print("cost", total)
print(plan)

pts = rng.uniform(0, 10, (12, 2))
K = nx.Graph()
for i in range(12):
    for j in range(i):
        K.add_edge(i, j, weight=float(np.linalg.norm(pts[i] - pts[j])))
tree = nx.minimum_spanning_tree(K)
print(
    "pipes:",
    tree.number_of_edges(),
    " total length:",
    round(tree.size("weight"), 2),
)

def constrained_path(arcs, start, goal, limit):
    out = {}
    [out.setdefault(i, []).append((j, c, r)) for i, j, c, r in arcs]
    labels = {start: [(0, 0, (start,))]}
    queue = [(0, 0, (start,))]
    made = 0
    while queue:
        cost, used, way = heapq.heappop(queue)
        node = way[-1]
        if node == goal:
            return cost, used, way, made
        if (cost, used, way) not in labels[node]:
            continue  # was beaten later
        for j, c, r in out.get(node, []):
            new = (cost + c, used + r, way + (j,))
            made += 1
            if new[1] > limit or any(
                a <= new[0] and b <= new[1] for a, b, _ in labels.get(j, [])
            ):
                continue
            labels[j] = [
                l
                for l in labels.get(j, [])
                if not (new[0] <= l[0] and new[1] <= l[1])
            ] + [new]
            heapq.heappush(queue, new)

arcs2 = [
    ("s", 1, 1, 10),
    ("s", 2, 10, 3),
    (1, 2, 1, 2),
    (2, 1, 1, 2),
    (1, 3, 5, 7),
    (2, 3, 12, 3),
    (1, 4, 1, 1),
    (2, 4, 2, 3),
    (3, 4, 1, 7),
    (3, "t", 5, 2),
    (4, "t", 1, 7),
]
for limit in (30, 14, 9):
    print(
        "time limit",
        limit,
        "->",
        constrained_path(arcs2, "s", "t", limit)[:3],
    )

arcs3 = {
    k: ((6, 80) if k[0].startswith("week") else v) for k, v in arcs.items()
}
total, plan = flow_model(arcs3, balance)
print("cost", total, plan)
for e in crossing:
    H = G.copy()
    H.remove_edge(*e)
    print(
        "without",
        e,
        "flow",
        nx.maximum_flow_value(H, "s", "t"),
        " capacity was",
        G.edges[e]["capacity"],
    )
