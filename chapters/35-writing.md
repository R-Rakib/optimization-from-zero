---
title: Writing, Publishing and Being Trusted
part: 6
time: 50 min
lead: Good research that nobody understands does not exist. This chapter shows how to write an optimisation paper, how to answer reviewers, and how to make your work repeatable.
goals: Structure a paper; Write a model section that can be rebuilt; Answer reviewers calmly; Publish code and data
---
## A paper is an answer

A reader has one question: *what do you know that I did not know before?* Everything in the paper serves this answer.

| Section | Must answer | Common mistake |
|---|---|---|
| **Title** | what, for whom, how | nine fashionable words |
| **Abstract** | problem, idea, result **with a number** | only promises |
| **Introduction** | why it matters, the gap, the contributions | two pages about global warming |
| **Literature** | how others tried, where they stop | a list: "A did this. B did that." |
| **Problem and model** | assumptions, notation, constraints explained | symbols that were never defined |
| **Method** | why this one, how it works | a textbook copy |
| **Experiments** | questions, setting, results | tables without words |
| **Insights** | what should a manager do now? | repeating the numbers |
| **Conclusion** | answer, limits, next steps | new results |

::: story The lift
You step into a lift with the director. You have twenty seconds. "We looked at how the city collects waste. If trucks skip half-empty bins but take the neighbours along, they drive as far as today and half as many bins overflow." The doors open. If you can say this, you can write the paper. If you cannot, more tables will not help.
:::

**The order of writing** is not the order of reading: first the figures and tables, then the experiments, the model, the method, the literature, the introduction, and at the very end the abstract.

## The abstract in six sentences

1. The situation, and why it is important.
2. The problem that is not solved.
3. What you do.
4. How you do it.
5. The main result, **with a number**.
6. What it means for others.

## A model section that can be rebuilt

- State the **assumptions** as a numbered list. For each: is it realistic, and what happens if it is wrong?
- One **notation table**: sets, parameters (with units), decisions (with type).
- After each constraint, one sentence in words.
- Give each symbol **one** meaning. Do not use $t$ for time and for trucks.
- Say how large the model is: number of variables, binaries, constraints.

A small programme can test your notation. It compares the symbols in the formulas with the table.

```python
import re

model = r"""\min \sum_{j} f_j y_j + \sum_{i,j} c_{ij} d_i x_{ij} + \sum_{i} p_i u_i
\sum_{j} x_{ij} + u_i = 1 \forall i
\sum_{i} d_i x_{ij} \le s_j y_j \forall j"""
table = {
    "f": "opening cost",
    "c": "transport cost",
    "d": "demand",
    "x": "share served",
    "y": "site open",
    "s": "capacity",
    "i": "customer",
    "j": "site",
    "w": "waiting time",
}
used = set(
    re.findall(
        r"(?<![\\a-zA-Z])[a-zA-Z](?![a-zA-Z])",
        re.sub(r"\\[a-zA-Z]+", " ", model),
    )
)
print("used but not in the table:", sorted(used - set(table)))
print("in the table but never used:", sorted(set(table) - used))
```

## Tables from code, not by hand

Never type results. A copied number is wrong sooner or later. Let the code write the table, and let the paper include the file.

```python
import pandas as pd

res = pd.DataFrame(
    {
        "Instance": ["S1", "S2", "M1"],
        "MILP gap (%)": [0.0, 0.0, 4.812],
        "Heuristic gap (%)": [0.31, 0.0, 1.204],
        "Time (s)": [12.44, 30.9, 600],
    }
)  # invented numbers, only to show the format

def latex(df, bold):
    lines = [
        r"\begin{tabular}{l" + "r" * (df.shape[1] - 1) + "}",
        r"\toprule",
        " & ".join(c.replace("%", r"\%") for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        low = min(r[c] for c in bold)
        lines.append(
            " & ".join(
                (
                    r[c]
                    if isinstance(r[c], str)
                    else (
                        rf"\textbf{{{r[c]:.2f}}}"
                        if c in bold and r[c] == low
                        else f"{r[c]:.2f}"
                    )
                )
                for c in df.columns
            )
            + r" \\"
        )
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])

print(latex(res, ["MILP gap (%)", "Heuristic gap (%)"]))
```

## Language

- Short sentences. One idea in each.
- Prefer verbs: "we compare", not "a comparison is carried out".
- Strong words need proof: *novel, optimal, significant, efficient, robust, real-time*. Each has a technical meaning here.
- Tell what each table shows: "Table 3 shows that ...", not "Table 3 shows the results".

A little test for dangerous words:

```python
WATCH = {
    "optimal": "is the gap really 0?",
    "significant": "did you run a test?",
    "novel": "let the reader decide",
    "obviously": "delete",
    "real-time": "how many milliseconds?",
    "efficient": "compared with what?",
    "always": "one counterexample is enough",
    "proves": "a proof, or an experiment?",
}
draft = "Our novel algorithm is efficient and always finds the optimal solution. The improvement is significant, which obviously proves the value of the approach."
for s in re.split(r"(?<=\.)\s", draft):
    for w, q in WATCH.items():
        if re.search(rf"\b{w}\b", s, re.I):
            print(f"{w:12} -> {q}")
```

## Choosing a journal

Look at your own reference list. Where do the papers appear on which you build? This is your audience. Read the "aims and scope" and three recent issues. Ask your library about fees and agreements. Be careful with journals that write to **you**, promise a review in five days, and ask for money. The checklist *Think. Check. Submit.* helps.

Only one journal at a time. A preprint on arXiv or Optimization Online is usually allowed. Check the rules of the journal.

## Answering reviewers

Most papers are rejected or need a major revision. This is normal, also for professors.

1. Read the letter. Close it. Sleep.
2. Copy **every** comment into a document. Answer each one.
3. Thank briefly, answer directly, and quote the changed text with the page number.
4. If the reviewer misunderstood something, your text was unclear. Change the text.
5. You may disagree, politely, with a reason or an experiment.

```text name="Answers that work"
Comment 2.3: The assumption of independent disruptions is unrealistic.
Answer: We agree. We added regional events that hit all sites in a flood zone
(Section 3.2, page 9). The optimal number of protected sites rises from 2 to 3
(new Table 5). The main conclusion does not change.

Comment 2.4: The authors should compare with a genetic algorithm.
Answer: We added this comparison (Table 6), with equal time limits and 10 seeds.
```

(This exchange is invented as an example.)

## Repeatable research

Somebody else, or you in two years, must be able to press a button and get the same table.

```flow cap="A project that can be repeated"
data/ | raw, never changed -> src/ | model, methods -> run.py | seeds, settings -> results/ | csv files -> paper/ | tables, figures
```

- Fix the **seeds**. Write down the versions of Python, packages and the solver.
- Store every run with **all** its settings.
- Put the code on GitHub, and a frozen version on **Zenodo**, which gives a DOI.
- Add a licence and a README with three commands: install, run, make tables.
- If the data are secret, publish a generator that creates similar data.

```python
import hashlib, json, platform, sys, tempfile, pathlib
import numpy as np

def experiment(cfg):
    r = np.random.default_rng(cfg["seed"])
    x = r.uniform(0, 1, cfg["size"])
    return {
        "mean": round(float(x.mean()), 6),
        "max": round(float(x.max()), 6),
    }

def logged(cfg, folder):
    key = hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()
    ).hexdigest()[:10]
    f = pathlib.Path(folder) / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())["result"], "from the log"
    out = {
        "config": cfg,
        "result": experiment(cfg),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    f.write_text(json.dumps(out, indent=1))
    return out["result"], "calculated"

with tempfile.TemporaryDirectory() as d:
    for cfg in (
        {"seed": 1, "size": 100},
        {"seed": 2, "size": 100},
        {"seed": 1, "size": 100},
    ):
        print(cfg, *logged(cfg, d))
```

The name of each file is a fingerprint of its settings. If the settings are the same, nothing is calculated twice. If your computer stops at night, the study continues in the morning.

## Going deeper: ethics and strategy

**What is not allowed.** Inventing or "correcting" data. Hiding runs that do not fit. Copying text, also your own old text, without saying so. Sending the same paper to two journals. Selling or giving away authorship. Adding citations because a reviewer or editor wants more citations for himself: ask the editor for help in this case.

**Who is an author?** People who made a real contribution and can defend the work. Discuss the order of names **before** you start. The **CRediT** list (concept, method, software, writing ...) makes contributions visible.

**AI tools.** Follow the policy of the journal, and declare the use. You are responsible for every sentence, every formula and every reference. Do not upload other people's unpublished manuscripts, for example papers that you review, into public tools.

**Salami.** One strong paper brings more than four thin slices. But a thesis with one long model can honestly give two papers if they answer **two questions**, for example one about the method and one about the insights.

**Three supporting documents** that professors love: a one-page project summary, a clean GitHub repository, and a poster. If you apply for a master's or PhD position, they show more than your grades.

::: challenge
Take the results of the project in Chapter 36. Write a complete six-page paper in the style of your target journal. Give it to two people: one expert and one friend from another field. Ask both to write down the main result in one sentence. Compare the two sentences with yours.
:::

::: quiz
Q: What is most often missing in a weak abstract?
- The name of the solver
+ The main result with a number
- A list of all methods
! Readers decide with this sentence whether to go on.
Q: A reviewer misunderstood your model. What is the best reaction?
- Explain in the letter that the reviewer is wrong
+ Improve the text so that nobody can misunderstand it, and say so
- Ignore the comment
! Other readers would have the same problem.
Q: Why should a script create the tables of a paper?
+ Copied numbers become wrong when the experiments change
- It looks more modern
- Journals demand it
! The table is always equal to the newest results.
:::

::: try
1. Write the six-sentence abstract for a project of your own.
2. Run the "dangerous words" test on your last report.
3. Put one of your old projects on GitHub so that a friend can run it with three commands.
:::

::: answer
An example for the first question, for the waste study of Chapter 28 (numbers from that chapter's simulation): *Cities empty waste bins on fixed days, although bins fill at different speeds. Sensors tell us how full they are, but it is unclear which bins to visit when several are nearly full. We propose a rule with "must" bins, which would overflow soon, and "may" bins, which are close to them. We test it in a simulation with 45 bins over 120 days. Compared with emptying all bins every two days, it drives about 3% less and cuts overflows from 0.23 to 0.14 bins per day, with fewer than half of the visits. Cities can gain most of the value of sensors with a rule that a dispatcher can understand.*
:::

::: papers
- G. D. Gopen and J. A. Swan (1990), *The Science of Scientific Writing*, American Scientist 78. How readers read.
- [The CRediT taxonomy](https://credit.niso.org/), and [Think. Check. Submit.](https://thinkchecksubmit.org/)
- M. D. Wilkinson et al. (2016), [*The FAIR Guiding Principles for scientific data management and stewardship*](https://doi.org/10.1038/sdata.2016.18), Scientific Data 3.
- Book: J. M. Williams and J. Bizup, *Style: Lessons in Clarity and Grace* (Pearson).
:::
