---
title: What Operations Research Is, and Your First Model
part: 1
time: 40 min
lead: Every day somebody must decide how much to make, whom to visit first, or where to build. Operations research turns such decisions into mathematics, and lets a computer find the best answer.
goals: Explain operations research in plain words; Recognise the three parts of every optimisation model; Solve your first model in Python; Know the main families of problems
---
## Better decisions with mathematics

**Operations research** (OR) is the science of making good decisions with limited resources. It began in Britain shortly before the Second World War, when scientists were asked where to place the few radar stations and how to protect ships. After the war, the same methods moved into factories, airlines, hospitals and supply chains.

**Optimisation** is its main tool: finding the best among all allowed choices. Other tools are simulation, queueing theory, game theory and decision analysis. You will meet all of them in this book.

```flow cap="From a messy problem to a decision, and back again"
Real problem -> Model | mathematics -> Solver | computer -> Check the plan -> Decide -> Learn and improve
```

::: story Packing for a journey
Your bag may weigh 7 kg. You would like to take many things. Each has a weight and a usefulness. You try, take something out, put something else in, and feel unsure whether a better packing exists. An optimisation model does the same with one difference: at the end it can **prove** that no better packing exists.
:::

## The three parts of a model

Every optimisation model answers three questions.

1. **Decisions.** What may we choose? These are the **variables**.
2. **Objective.** What do we want to make large or small?
3. **Constraints.** Which rules must be respected?

A workshop makes chairs and tables. A chair earns 450 taka and needs 2 hours of cutting and 1 hour of painting. A table earns 700 taka and needs 3 hours and 2 hours. Each week there are 120 hours for cutting and 70 for painting.

$$
\begin{aligned}
\max\quad & 450\,c + 700\,t \\
\text{subject to}\quad & 2c + 3t \le 120 \quad\text{(cutting)}\\
& c + 2t \le 70 \quad\text{(painting)}\\
& c,\ t \ge 0
\end{aligned}
$$

Try to find the best plan by hand for two minutes. Then play with the figure.

{{w:lp}}

Notice where the best plan sits. It is always at a **corner** of the blue area. When you turn the orange line slowly, the best plan stays where it is for a while, and then jumps to the next corner. Chapter 3 is built on this observation.

## Solving it with Python

We use **HiGHS**, one of the strongest free solvers. It comes with a Python package called `highspy`.

```python
import highspy

h = highspy.Highs()
h.silent()                                   # no long report
chairs = h.addVariable(lb=0, name="chairs")
tables = h.addVariable(lb=0, name="tables")

cutting = h.addConstr(2 * chairs + 3 * tables <= 120, name="cutting")
painting = h.addConstr(chairs + 2 * tables <= 70, name="painting")
h.maximize(450 * chairs + 700 * tables)

print(h.modelStatusToString(h.getModelStatus()))
print("chairs:", round(h.val(chairs), 2), " tables:", round(h.val(tables), 2))
print("profit:", h.getObjectiveValue(), "taka")
```

::: lines
h = highspy.Highs() || Makes an empty model.
h.addVariable(lb=0, ...) || One decision. `lb=0` is the lower bound: we cannot make a negative number of chairs.
h.addConstr(...) || One rule. You write it almost as on paper.
h.maximize(...) || Sets the objective and starts the solver.
h.val(chairs) || The best value that was found for this decision.
:::

The solver does not try all plans. It uses the structure of the problem, and gives a plan together with a guarantee.

## Always check the plan

A solver answers the question that you **wrote**, and not the one that you meant. So check three things each time.

```python
c, t = h.val(chairs), h.val(tables)
print("cutting hours used: ", 2 * c + 3 * t, "of 120")
print("painting hours used:", c + 2 * t, "of 70")
print(
    "status is optimal:  ",
    h.getModelStatus() == highspy.HighsModelStatus.kOptimal,
)
```

| Status | Meaning | What to do |
|---|---|---|
| Optimal | The best plan was found and proved | Check that it makes sense |
| Infeasible | No plan respects all rules | Find rules that contradict each other |
| Unbounded | Profit can grow for ever | You forgot a limit |
| Time limit | A plan may exist, but it is not proved to be best | Look at the gap (Chapter 6) |

Here is what the two failures look like.

```python
def tiny(rules):
    m = highspy.Highs()
    m.silent()
    x = m.addVariable(lb=0)
    for low, high in rules:
        m.addConstr(x >= low)
        if high is not None:
            m.addConstr(x <= high)
    m.maximize(x)
    return m.modelStatusToString(m.getModelStatus())

print("x >= 5 and x <= 3:", tiny([(5, 3)]))
print("x >= 5 and nothing else:", tiny([(5, None)]))
```

::: warn The computer believes you
If you forget the rule that a truck has limited space, the model will load a thousand tonnes on it and call this optimal. When a result looks too good, look for the missing constraint.
:::

## The families of optimisation

What you call a problem depends on its variables, its functions and its uncertainty. This table is a map of the book.

| Family | What is special | Chapter |
|---|---|---|
| Linear programming (LP) | all relations are straight lines | 3, 4 |
| Integer programming (MILP) | some decisions are whole numbers or yes-no | 5, 6 |
| Network models | flows on roads, pipes and links | 7, 9, 10 |
| Nonlinear programming | curves appear | 11 |
| Multi-objective | several goals that disagree | 12, 13 |
| Heuristics | good answers without proof, quickly | 14 |
| Stochastic and robust | the future is uncertain | 18, 19 |
| Dynamic programming | decisions follow one another in time | 17 |
| Game theory and bilevel | others decide too | 21 |

## Good, better, optimal

Three words are often mixed up in research papers.

- A **feasible** plan respects all rules.
- An **optimal** plan is feasible, and no feasible plan is better.
- A **heuristic** plan is feasible and hopefully good, but without a guarantee.

A model also is never reality. The statistician George Box wrote that all models are wrong, but some are useful. The optimal plan of a poor model can be worse than the good plan of an experienced manager. So the most valuable skill in this field is not solving. It is deciding what belongs in the model.

## What this book expects

You need a little Python: variables, lists, loops and functions. If that is new to you, read the first four chapters of the companion book [*AI from Zero*](https://r-rakib.github.io/ai-from-zero/). School mathematics is enough for the main text. Each chapter has a section called *Going deeper* for readers who do research. Beginners can skip it at first.

## Going deeper: why some problems are hard

Suppose you must choose among $n$ yes-no decisions. There are $2^n$ combinations. For $n = 50$ a computer that checks a billion plans each second needs 13 days. For $n = 100$ it needs far longer than the age of the universe.

**Complexity theory** sorts problems by how the work grows with the size.

- **P:** problems that can be solved in polynomial time, such as linear programs, shortest paths and assignment.
- **NP:** problems whose answers can be **checked** in polynomial time.
- **NP-hard:** problems at least as hard as everything in NP. No polynomial method is known, and most researchers believe that none exists. Vehicle routing, scheduling and facility location are here.

```python
import itertools, time

def best_by_force(values, weights, limit):
    best = 0
    for pick in itertools.product((0, 1), repeat=len(values)):
        if sum(w for w, p in zip(weights, pick) if p) <= limit:
            best = max(best, sum(v for v, p in zip(values, pick) if p))
    return best

import random

random.seed(1)
for n in (10, 14, 18):
    v = [random.randint(10, 99) for _ in range(n)]
    w = [random.randint(5, 40) for _ in range(n)]
    t = time.perf_counter()
    force = best_by_force(v, w, sum(w) // 2)
    t = time.perf_counter() - t
    m = highspy.Highs()
    m.silent()
    x = m.addBinaries(n)
    m.addConstr(m.qsum(w[i] * x[i] for i in range(n)) <= sum(w) // 2)
    m.maximize(m.qsum(v[i] * x[i] for i in range(n)))
    print(
        f"{n} items: {2**n:7,} plans; brute force {force}, solver {m.getObjectiveValue():.0f}, equal: {force == round(m.getObjectiveValue())}"
    )
```

NP-hard does **not** mean "impossible to solve". It speaks about the worst case for growing sizes. Modern solvers prove optimality for many real models with a hundred thousand integer decisions. In a paper, never write "the problem is NP-hard, therefore we use a genetic algorithm" and stop there. Reviewers will ask: how large are your instances, and what does an exact solver do on them within one hour?

::: challenge
Show that vehicle routing is at least as hard as the travelling salesman problem. Hint: what happens if you have one truck with unlimited space? This argument, turning a known hard problem into a special case of yours, is how NP-hardness is proved in papers.
:::

::: quiz
Q: Which part of the model is "each truck carries at most 10 tonnes"?
- A decision
- The objective
+ A constraint
! It is a rule that every plan must respect.
Q: The solver says "infeasible". What does it mean?
- The computer is too slow
+ No plan respects all the rules together
- The profit is zero
! At least two rules contradict each other, or a number is wrong.
Q: What can an exact solver give that a heuristic cannot?
+ A proof that no better plan exists
- A faster answer
- A prettier plan
! The proof comes from a bound, which you will meet in Chapter 6.
:::

::: try
1. Overtime adds 10 painting hours. How much more profit is possible?
2. A stool earns 300 taka and needs 1 hour of cutting and 1.5 hours of painting. Add it to the model. Is it produced?
3. Write down one decision from your own week. Name its variables, its objective and its constraints.
:::

::: answer
```python
def workshop(paint=70, stool=False):
    m = highspy.Highs()
    m.silent()
    c, t, s = (m.addVariable(lb=0) for _ in range(3))
    if not stool:
        m.addConstr(s <= 0)
    m.addConstr(2 * c + 3 * t + 1 * s <= 120)
    m.addConstr(c + 2 * t + 1.5 * s <= paint)
    m.maximize(450 * c + 700 * t + 300 * s)
    return round(m.getObjectiveValue()), [
        round(m.val(v), 1) for v in (c, t, s)
    ]

print("today:       ", workshop())
print("with overtime:", workshop(paint=80))
print("with stools: ", workshop(stool=True))
```
:::

::: papers
- F. S. Hillier and G. J. Lieberman, *Introduction to Operations Research* (McGraw-Hill). The classic first book.
- H. P. Williams, *Model Building in Mathematical Programming*, 5th edition (Wiley, 2013). The best book on the art of modelling.
- Q. Huangfu and J. A. J. Hall (2018), *Parallelizing the dual revised simplex method*, Mathematical Programming Computation 10. The method behind HiGHS.
:::
