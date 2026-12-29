# Chapter 33: Finding a Research Question
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

# --- optional: needs the internet
# import requests
# 
# r = requests.get(
#     "https://api.openalex.org/works",
#     params={
#         "search": '"closed-loop supply chain" AND "network design" AND resilience',
#         "filter": "from_publication_date:2020-01-01,type:article",
#         "sort": "cited_by_count:desc",
#         "per-page": 50,
#     },
# )
# for w in r.json()["results"][:10]:
#     print(w["publication_year"], w["cited_by_count"], w["title"], w["doi"])

import itertools
import pandas as pd

cols = [
    "year",
    "network",
    "reverse flow",
    "uncertain",
    "disruption",
    "emissions",
    "exact method",
    "real data",
]
T = pd.DataFrame(
    [
        ["Geoffrion & Graves", 1974, 1, 0, 0, 0, 0, 1, 1],
        ["Shen et al.", 2003, 1, 0, 1, 0, 0, 1, 0],
        ["Savaskan et al.", 2004, 0, 1, 0, 0, 0, 1, 0],
        ["Snyder & Daskin", 2005, 1, 0, 0, 1, 0, 1, 0],
        ["Tomlin", 2006, 0, 0, 1, 1, 0, 1, 0],
        ["Zeng & Zhao", 2013, 1, 0, 1, 0, 0, 1, 0],
        ["Simchi-Levi et al.", 2015, 1, 0, 0, 1, 0, 1, 1],
        ["Graves & Willems", 2000, 1, 0, 1, 0, 0, 1, 1],
    ],
    columns=["paper"] + cols,
).set_index("paper")
print(T.to_string())
topics = cols[1:]
print("\npairs that appear together least often:")
pairs = {
    (a, b): int((T[a] & T[b]).sum())
    for a, b in itertools.combinations(topics, 2)
}
for (a, b), n in sorted(pairs.items(), key=lambda q: q[1])[:6]:
    print(f"  {a} + {b}: {n} paper(s)")

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

titles = """Solution of a large-scale traveling-salesman problem|Scheduling of vehicles from a central depot to a number of delivery points|An adaptive large neighborhood search heuristic for the pickup and delivery problem with time windows|Hybrid genetic search for the vehicle routing problem|Attention learn to solve routing problems|Neural combinatorial optimization algorithms for solving vehicle routing problems
Multicommodity distribution system design by Benders decomposition|Facility location and supply chain management a review|Supply chain network design under uncertainty|Reliability models for facility location the expected failure cost case|A joint location inventory model|The maximal covering location problem
Closed-loop supply chain models with product remanufacturing|The evolution of closed-loop supply chain research|Reverse logistics and closed-loop supply chain a review|Resilience in closed-loop supply chain a systematic literature review|Closing the gap a review of the literature on closed-loop supply chains|Quantitative models for reverse logistics a review
Solving two-stage robust optimization problems using a column-and-constraint generation method|The price of robustness|Data-driven distributionally robust optimization using the Wasserstein metric|Robust convex optimization|Optimization of conditional value-at-risk|Monte Carlo bounding techniques for stochastic programs""".replace(
    "\n", "|"
).split(
    "|"
)
V = TfidfVectorizer(
    stop_words="english", ngram_range=(1, 2), sublinear_tf=True
)
X = V.fit_transform(titles)
km = KMeans(4, n_init=20, random_state=0).fit(X)
words = np.array(V.get_feature_names_out())
for k in range(4):
    print(
        f"group {k + 1} ({(km.labels_ == k).sum()} titles): {', '.join(words[np.argsort(-km.cluster_centers_[k])[:5]])}"
    )
q = V.transform(["robust closed-loop supply chain under disruption"])
best = np.argsort(-(X @ q.T).toarray()[:, 0])[:3]
print("closest to my idea:")
[print("  -", titles[i]) for i in best]
