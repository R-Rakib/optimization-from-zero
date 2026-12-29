---
title: Networks, Paths, Flows and Assignments
part: 2
time: 60 min
lead: Roads, pipes, power lines and supply chains are networks. Their problems have such a beautiful structure that they can be solved thousands of times faster than general models.
goals: Find shortest paths with Dijkstra's method; Send as much as possible through a network; Match people and jobs; See many problems as minimum-cost flow
---
## Nodes and arcs

A **network** has **nodes** (cities, machines, moments in time) and **arcs** (roads, jobs, waiting). Arcs can have a cost and a capacity. Once you see a problem as a network, a fast method is usually waiting for you.

## The shortest path

What is the quickest way from the port to the factory? In 1956 Edsger Dijkstra found a method while drinking coffee.

::: story Water in the streets
Pour water on the ground at the starting point. It flows at the same speed along all streets. The moment at which it reaches a crossing is the shortest travel time to this crossing. Dijkstra's method follows the front of the water: always continue from the crossing that gets wet next.
:::

```python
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
```

The method needs lengths that are not negative. With negative lengths (a road where you **earn** money), use Bellman-Ford, which also detects endless money loops. For all pairs, use Floyd-Warshall. For a road map of a whole country, navigation systems prepare the network first, with contraction hierarchies, and then answer in microseconds.

## Maximum flow and minimum cut

How many trucks per hour can go from the port to the capital? Each road has a capacity. The answer is limited by the narrowest **set** of roads, not by a single one.

A **cut** divides the nodes into two groups, one with the start and one with the goal. All flow must cross it. So the capacity of any cut is an upper bound for any flow. The famous theorem of Ford and Fulkerson says that the best of both are equal: **the maximum flow equals the minimum cut**. It is linear programming duality in the clothes of a network.

```python cap="Maximum flow. The dashed arcs form the minimum cut: the true bottleneck"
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
```

To send more, you must widen a road in the cut. Widening any other road is useless. The same idea finds the critical links of a supply network (Chapter 26).

## The assignment problem

Five drivers, five tours, and a cost for each pair. Each driver gets one tour. There are $5! = 120$ possibilities, and for 30 drivers there are about $10^{32}$. The **Hungarian method** solves it in a fraction of a second.

```python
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
```

Greedy choices look clever at first and become expensive at the end. This happens in many real dispatch offices.

## One model for all: minimum-cost flow

Give each node a balance $b_i$: positive for supply, negative for demand, zero for passing through. Then

$$\min \sum_{(i,j)} c_{ij}x_{ij} \quad \text{s.t.}\quad \sum_j x_{ij} - \sum_j x_{ji} = b_i\;\;\forall i, \qquad 0 \le x_{ij} \le u_{ij}$$

What leaves a node minus what enters it is its balance. Shortest path, maximum flow, transport and assignment are all special cases.

| Problem | How it becomes a flow |
|---|---|
| Shortest path | send 1 unit from start to goal |
| Transport | mills have supply, cities have demand |
| Assignment | each driver supplies 1, each tour needs 1 |
| Storage over time | an arc from "week 1" to "week 2" is keeping goods |

The last row is a great trick. In a **time-expanded network**, each place appears once for every period.

```python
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
```

The model bought early in the cheap weeks, and stored for the expensive third week. And all amounts are **whole numbers**, although we never asked for that. This is no accident.

::: key The integrality gift
If all supplies, demands and capacities are whole numbers, a minimum-cost flow problem always has a whole-number optimal solution. You may solve it as a simple LP. (The reason is the total unimodularity of Chapter 5.)
:::

The gift is lost as soon as you add a rule that links different arcs, such as a common budget or several products that share a truck. Then you have a **multi-commodity** problem and need integer variables again.

## Connecting everything: spanning trees

A village needs water pipes that connect all houses with the least pipe. This is the **minimum spanning tree**. Here the greedy way is perfect: always add the shortest pipe that does not close a circle (Kruskal).

```python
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
```

Why does greedy work here and not for assignment? Spanning trees form a **matroid**, a structure in which a local best choice never blocks the global best. Knowing whether your problem is a matroid tells you whether a greedy method can be trusted.

## Going deeper: potentials, and paths with limits

**Dual of the shortest path.** The dual variables $\pi_i$ of the flow rules are **potentials**, in this case the distances from the start. An arc is unattractive if its reduced cost $c_{ij} + \pi_i - \pi_j$ is positive. A flow is optimal exactly when no arc with free capacity has a negative reduced cost, in other words when the remaining network has no cycle with a negative total. The **network simplex** method uses this. It stores a spanning tree in place of a matrix, and is often a hundred times faster than a general solver.

**A\* search.** If you know a lower bound for the remaining distance, for example the straight line, add it to the priority in Dijkstra. The search then looks toward the goal. The result stays exact as long as the bound is never too high.

**Resource-constrained shortest paths.** Add a rule: the way may take at most 8 hours, or carry at most 10 tonnes. Now one number per node is not enough, because a more expensive but shorter way may be needed later. We keep several **labels** (cost, time) for each node, and delete those that are beaten in both. This problem is NP-hard, but labels work well. It is the engine inside the best exact methods for vehicle routing (Chapter 16).

```python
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
```

As the limit gets tighter, the way becomes more expensive. With $\text{cost}(L)$ as a function of the limit, you get a Pareto front of cost and time (Chapter 12).

::: challenge
Build a time-expanded network for a small bus company: trips are nodes, and an arc connects two trips if one bus can do the second after the first. Show that the smallest number of buses is a minimum-cost flow, or a bipartite matching. This is the **vehicle scheduling problem**.
:::

::: quiz
Q: You widen a road that is not part of the minimum cut. What happens to the maximum flow?
- It grows
+ It stays the same
- It falls
! The bottleneck is still there.
Q: Why does the assignment problem need no integer variables?
+ All corners of its relaxation are whole
- The numbers are small
- The Hungarian method rounds
! The matrix is totally unimodular.
Q: Dijkstra's method can fail if ...
- there are too many nodes
- two paths have the same length
+ some lengths are negative
! A finished node might later be reached more cheaply.
:::

::: try
1. In the storage example, raise the storage cost from 2 to 6. What changes?
2. A company has 3 trucks in Dhaka, 2 in Khulna, and needs 1 in Sylhet, 2 in Bogura and 2 in Barishal. Model it as a transport problem with your own distances.
3. Show with networkx that removing one arc of the minimum cut lowers the flow by exactly its capacity.
:::

::: answer
```python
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
```
:::

::: papers
- E. W. Dijkstra (1959), *A note on two problems in connexion with graphs*, Numerische Mathematik 1.
- L. R. Ford and D. R. Fulkerson (1956), *Maximal flow through a network*, Canadian Journal of Mathematics 8.
- H. W. Kuhn (1955), *The Hungarian method for the assignment problem*, Naval Research Logistics Quarterly 2.
- Book: R. K. Ahuja, T. L. Magnanti and J. B. Orlin, *Network Flows* (Prentice Hall, 1993).
:::
