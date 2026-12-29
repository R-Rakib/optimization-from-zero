---
title: Finding a Research Question
part: 6
time: 50 min
lead: "What is my gap?" is the question that costs students the most sleep. A gap is not a missing word in a title. This chapter gives you a way to find one that is worth a year of your life.
goals: Search the literature systematically; Read papers quickly and well; Build a gap table; Turn a gap into a question that can be answered
---
## What a gap is, and what it is not

| Weak | Strong |
|---|---|
| "Nobody has combined A, B, C, D and E in one model" | "Models assume that returns do not depend on quality. Our data show that they do, and this changes the best design" |
| "First study for country X" | "In country X, small collectors do most of the work. Existing models cannot represent them, because ..." |
| "We use a new algorithm" | "Existing exact methods stop at 50 sites. Real networks have 400" |

The weak ones describe what is **missing**. The strong ones explain **why it matters**. A gap is an unanswered question for which the answer would change a decision, a theory or a method.

::: story The missing dish
A cook says: "No restaurant in town serves fish with chocolate and mustard." True. But perhaps there is a reason. Another cook says: "Office workers here have 20 minutes, and every lunch takes 40." The second one has found a gap. The first one has found an empty cell in a table.
:::

## Four sources of good questions

1. **A practical problem.** Talk to a planner. Ask: "Which decision annoys you every week?" and "What do you do when the plan fails?"
2. **An assumption that is wrong.** Read the assumptions of ten papers. Which one would make a practitioner laugh?
3. **A limit of a method.** Too slow, too small, no guarantee.
4. **Contradicting results.** Two papers say the opposite. Find out when each is right.

## Search like a detective

**Step 1: words.** Write the topic as groups of synonyms. Join with OR inside a group, and with AND between the groups.

```text name="Search string"
("closed-loop" OR "reverse logistics" OR remanufactur*)
AND ("network design" OR "facility location")
AND (uncertain* OR stochastic OR robust OR resilien*)
```

**Step 2: places.** Scopus and Web of Science (with your library), Google Scholar (broad, but it cannot be repeated exactly), and OpenAlex, Semantic Scholar and Crossref, which are free and can be used by a programme.

```python norun="needs the internet"
import requests

r = requests.get(
    "https://api.openalex.org/works",
    params={
        "search": '"closed-loop supply chain" AND "network design" AND resilience',
        "filter": "from_publication_date:2020-01-01,type:article",
        "sort": "cited_by_count:desc",
        "per-page": 50,
    },
)
for w in r.json()["results"][:10]:
    print(w["publication_year"], w["cited_by_count"], w["title"], w["doi"])
```

**Step 3: snowball.** Take the five best papers. Look **backward** (what do they cite?) and **forward** (who cites them?). After two rounds, the same names return. Then you are nearly complete.

**Step 4: write down what you did.** Database, date, search string, number of hits, reasons for exclusion. The **PRISMA** diagram is the standard for systematic reviews.

## Read in three passes

1. **Five minutes:** title, abstract, figures, conclusion. Is it relevant? Most papers end here.
2. **One hour:** the model, the assumptions, the experiments. Skip the proofs. Write a card.
3. **A day:** only for the three to five papers that you build on. Reproduce one result with code.

```text name="A reading card"
Question:        What did they want to know?
Model:           sets, decisions, objectives, uncertainty
Method:          exact? heuristic? size of the solved cases?
Data:            real, public, random?
Main finding:    one sentence in YOUR words
Hidden limit:    what do they NOT say, or say in half a sentence?
Useful for me:   baseline? data? idea?
```

The line "hidden limit" is where your gap lives.

## The gap table

Put the papers in rows and the properties in columns. Here is a small table with papers that this book cites. (The marks are my own short reading. For your thesis, make your own from the full texts.)

```python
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
```

With 80 papers, this little programme shows you the empty corners. But now the real work begins. For each empty cell ask three questions.

1. **Is it empty for a good reason?** Perhaps it is unimportant, or impossible to measure.
2. **Would the answer change anything?** For whom?
3. **Can I do it** with my data, my time and my skills?

::: warn The combination trap
"Multi-period, multi-product, multi-objective, fuzzy, robust, sustainable, resilient, with blockchain." Reviewers are tired of such titles. Each extra word needs a reason, and an experiment that shows its effect. A model with **two** new elements that are deeply understood is worth more than one with nine.
:::

## From gap to question

A good research question can be answered with "yes", "no" or a number, and it can **fail**.

| Vague | Sharp |
|---|---|
| "To study resilience in recycling networks" | "How much must a recycling network pay to keep 90% of its service when any single centre fails?" |
| "To develop an efficient algorithm" | "Does adding scenario-wise cuts reduce the time to a 1% gap on networks with more than 200 sites?" |

Use this sentence and fill the gaps: *We study* **[decision]** *for* **[who]** *under* **[difficulty]**. *Present models* **[limit]**. *We* **[idea]**, *and we find that* **[result with a number]**.

If you cannot yet write the last part, write your **guess**. It is your hypothesis.

## Where the field is moving

This is a personal selection, from recent reviews and from what appears in the journals. Use it as a starting point for your search, not as a list of finished topics.

- **Resilient closed loops.** Recent systematic reviews (for example Dang and colleagues, 2026) say that most resilience studies look at forward flows only.
- **Decision-dependent uncertainty.** Our action changes the probabilities: maintenance, deposits, trust.
- **Prediction and optimisation as one system** (Chapter 29), with real data and strong baselines.
- **Learning inside solvers** (Chapter 30), and generalisation to new sizes.
- **Reliable language model assistants** (Chapter 31).
- **Digital twins with real feedback.** Recent reviews (Roman and colleagues, 2025; Liu and colleagues, 2026) discuss how far the word is from the practice.
- **Fairness** in humanitarian and public logistics (Chapter 28), tested with the people concerned.
- **Informal sectors and small firms** in the Global South, which hardly appear in the models.
- **Reproducibility.** Repeating famous computational studies with modern solvers is useful, publishable and educational.

## Going deeper: let the computer help with the reading

With hundreds of abstracts, simple text methods save days. **TF-IDF** turns each title or abstract into a vector of important words. Similar vectors mean similar topics. We test it on 24 real titles from this book.

```python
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
```

Titles alone are thin. With abstracts the groups become clean, and with sentence embeddings even better. **Active learning** goes one step further: you mark 20 papers as "relevant" or "not", a classifier sorts the rest, you mark the top ones, and so on. The free tool *ASReview* does this for screening.

**Language models as reading helpers.** They are good at explaining a paragraph, at comparing two methods, and at finding words for a search. They are **not** a source. Never cite a paper that you have not opened. Check title, authors, year and DOI of each reference by hand. An invented reference in a thesis can end a career before it begins.

::: challenge
Do a mini systematic review in one weekend: one question, one database, one search string, at most 60 hits, a PRISMA diagram, a gap table with 15 papers, and one page of text. Give it to your supervisor on Monday. It is the best possible start for a conversation.
:::

::: quiz
Q: Which gap is the strongest?
- "No study uses fuzzy numbers for our city"
+ "Models assume a constant return rate, but it depends on the price, and this changes the design"
- "There are few papers from 2026"
! It names a wrong assumption and its consequence.
Q: What does forward snowballing mean?
- Reading the references of a paper
+ Finding newer papers that cite it
- Sorting papers by year
! Backward looks at the references, forward at the citations.
Q: An AI assistant gives you a perfect reference. What do you do?
- Cite it
- Ask the assistant if it is real
+ Open the DOI and read the paper
! Invented references look exactly like real ones.
:::

::: try
1. Write the "We study ..." sentence for your present project. Show it to somebody outside your field.
2. Make reading cards for three papers from the lists in Part 4 of this book.
3. Add three papers of your own to the gap table and run it again.
:::

::: answer
There is no single answer here. A good test: after reading your sentence, a friend should be able to tell you **who** could use the result, and **what** would prove you wrong.
:::

::: papers
- M. J. Page et al. (2021), [*The PRISMA 2020 statement*](https://doi.org/10.1136/bmj.n71), BMJ 372.
- S. Keshav (2007), *How to Read a Paper*, ACM SIGCOMM Computer Communication Review 37(3). Two pages that save months.
- E.-A. Roman et al. (2025), [*State of the Art of Digital Twins in Improving Supply Chain Resilience*](https://doi.org/10.3390/logistics9010022), Logistics 9(1).
- Book: W. C. Booth et al., *The Craft of Research* (University of Chicago Press).
:::
