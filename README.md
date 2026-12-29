# Optimization from Zero

**Operations research and supply chains for research.** An interactive book that takes you from your first small model to the methods of today's papers. 36 chapters, easy English, code explained line by line, free solvers only, and a "Going deeper" section in every chapter for intermediate and advanced readers.

- **Read online (interactive):** https://r-rakib.github.io/optimization-from-zero/
- **PDF:** [docs/optimization-from-zero.pdf](docs/optimization-from-zero.pdf)
- **Practice code:** one notebook per chapter in [`notebooks/`](notebooks), or plain Python in [`scripts/`](scripts)
- **Download everything:** [zip file](https://github.com/R-Rakib/optimization-from-zero/archive/refs/heads/main.zip)

## Run the practice code

The easiest way is Google Colab: use the links in the table. On your own computer:

```bash
git clone https://github.com/R-Rakib/optimization-from-zero.git
cd optimization-from-zero
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
jupyter lab notebooks
```

Cells that need the internet or a key are marked **Optional cell**. All other cells were run before publication, and their output is saved in the notebooks.

## Chapters

### Part 1. Foundations of Optimisation

| | Chapter | Practice |
|---|---|---|
| 1 | [What Operations Research Is, and Your First Model](https://r-rakib.github.io/optimization-from-zero/01-first-model.html) | [notebook](notebooks/01-first-model.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/01-first-model.ipynb) · [script](scripts/01-first-model.py) |
| 2 | [Building Models in Python](https://r-rakib.github.io/optimization-from-zero/02-modelling-in-python.html) | [notebook](notebooks/02-modelling-in-python.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/02-modelling-in-python.ipynb) · [script](scripts/02-modelling-in-python.py) |
| 3 | [Linear Programming and the Simplex Method](https://r-rakib.github.io/optimization-from-zero/03-simplex.html) | [notebook](notebooks/03-simplex.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/03-simplex.ipynb) · [script](scripts/03-simplex.py) |
| 4 | [Duality and Sensitivity, or What Is It Worth?](https://r-rakib.github.io/optimization-from-zero/04-duality.html) | [notebook](notebooks/04-duality.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/04-duality.ipynb) · [script](scripts/04-duality.py) |
| 5 | [Integer Programming and the Art of Modelling](https://r-rakib.github.io/optimization-from-zero/05-integer-modelling.html) | [notebook](notebooks/05-integer-modelling.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/05-integer-modelling.ipynb) · [script](scripts/05-integer-modelling.py) |
| 6 | [Branch and Bound, Cuts, and How to Read a Solver](https://r-rakib.github.io/optimization-from-zero/06-branch-and-bound.html) | [notebook](notebooks/06-branch-and-bound.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/06-branch-and-bound.ipynb) · [script](scripts/06-branch-and-bound.py) |

### Part 2. Networks, Schedules and Routes

| | Chapter | Practice |
|---|---|---|
| 7 | [Networks, Paths, Flows and Assignments](https://r-rakib.github.io/optimization-from-zero/07-networks.html) | [notebook](notebooks/07-networks.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/07-networks.ipynb) · [script](scripts/07-networks.py) |
| 8 | [Scheduling, Who Does What, and When](https://r-rakib.github.io/optimization-from-zero/08-scheduling.html) | [notebook](notebooks/08-scheduling.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/08-scheduling.ipynb) · [script](scripts/08-scheduling.py) |
| 9 | [The Travelling Salesman and Vehicle Routing](https://r-rakib.github.io/optimization-from-zero/09-routing.html) | [notebook](notebooks/09-routing.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/09-routing.ipynb) · [script](scripts/09-routing.py) |
| 10 | [Location and Network Design](https://r-rakib.github.io/optimization-from-zero/10-location.html) | [notebook](notebooks/10-location.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/10-location.ipynb) · [script](scripts/10-location.py) |

### Part 3. Advanced Methods

| | Chapter | Practice |
|---|---|---|
| 11 | [Nonlinear and Convex Optimisation](https://r-rakib.github.io/optimization-from-zero/11-nonlinear.html) | [notebook](notebooks/11-nonlinear.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/11-nonlinear.ipynb) · [script](scripts/11-nonlinear.py) |
| 12 | [Many Goals at Once](https://r-rakib.github.io/optimization-from-zero/12-multiobjective.html) | [notebook](notebooks/12-multiobjective.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/12-multiobjective.ipynb) · [script](scripts/12-multiobjective.py) |
| 13 | [Choosing Among Alternatives, AHP, TOPSIS, VIKOR](https://r-rakib.github.io/optimization-from-zero/13-mcdm.html) | [notebook](notebooks/13-mcdm.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/13-mcdm.ipynb) · [script](scripts/13-mcdm.py) |
| 14 | [Heuristics and Metaheuristics](https://r-rakib.github.io/optimization-from-zero/14-heuristics.html) | [notebook](notebooks/14-heuristics.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/14-heuristics.ipynb) · [script](scripts/14-heuristics.py) |
| 15 | [Benders Decomposition](https://r-rakib.github.io/optimization-from-zero/15-benders.html) | [notebook](notebooks/15-benders.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/15-benders.ipynb) · [script](scripts/15-benders.py) |
| 16 | [Column Generation and Lagrangian Relaxation](https://r-rakib.github.io/optimization-from-zero/16-column-generation.html) | [notebook](notebooks/16-column-generation.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/16-column-generation.ipynb) · [script](scripts/16-column-generation.py) |
| 17 | [Dynamic Programming and Decisions Over Time](https://r-rakib.github.io/optimization-from-zero/17-dynamic-programming.html) | [notebook](notebooks/17-dynamic-programming.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/17-dynamic-programming.ipynb) · [script](scripts/17-dynamic-programming.py) |
| 18 | [Stochastic Programming](https://r-rakib.github.io/optimization-from-zero/18-stochastic.html) | [notebook](notebooks/18-stochastic.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/18-stochastic.ipynb) · [script](scripts/18-stochastic.py) |
| 19 | [Robust and Distributionally Robust Optimisation](https://r-rakib.github.io/optimization-from-zero/19-robust.html) | [notebook](notebooks/19-robust.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/19-robust.ipynb) · [script](scripts/19-robust.py) |
| 20 | [Queues, Simulation, and Optimising a Simulation](https://r-rakib.github.io/optimization-from-zero/20-simulation.html) | [notebook](notebooks/20-simulation.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/20-simulation.ipynb) · [script](scripts/20-simulation.py) |
| 21 | [Game Theory and Bilevel Optimisation](https://r-rakib.github.io/optimization-from-zero/21-games.html) | [notebook](notebooks/21-games.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/21-games.ipynb) · [script](scripts/21-games.py) |

### Part 4. Supply Chain Optimisation

| | Chapter | Practice |
|---|---|---|
| 22 | [Forecasting and Inventory](https://r-rakib.github.io/optimization-from-zero/22-inventory.html) | [notebook](notebooks/22-inventory.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/22-inventory.ipynb) · [script](scripts/22-inventory.py) |
| 23 | [Production Planning and Lot Sizing](https://r-rakib.github.io/optimization-from-zero/23-production.html) | [notebook](notebooks/23-production.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/23-production.ipynb) · [script](scripts/23-production.py) |
| 24 | [Supply Chain Network Design](https://r-rakib.github.io/optimization-from-zero/24-network-design.html) | [notebook](notebooks/24-network-design.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/24-network-design.ipynb) · [script](scripts/24-network-design.py) |
| 25 | [Closed-Loop, Green and Circular Supply Chains](https://r-rakib.github.io/optimization-from-zero/25-closed-loop.html) | [notebook](notebooks/25-closed-loop.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/25-closed-loop.ipynb) · [script](scripts/25-closed-loop.py) |
| 26 | [Risk, Disruption and Resilience](https://r-rakib.github.io/optimization-from-zero/26-resilience.html) | [notebook](notebooks/26-resilience.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/26-resilience.ipynb) · [script](scripts/26-resilience.py) |
| 27 | [Coordination, Contracts and the Bullwhip Effect](https://r-rakib.github.io/optimization-from-zero/27-coordination.html) | [notebook](notebooks/27-coordination.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/27-coordination.ipynb) · [script](scripts/27-coordination.py) |
| 28 | [Waste, Relief and Blood, Logistics for People](https://r-rakib.github.io/optimization-from-zero/28-public-logistics.html) | [notebook](notebooks/28-public-logistics.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/28-public-logistics.ipynb) · [script](scripts/28-public-logistics.py) |

### Part 5. Optimisation Meets AI

| | Chapter | Practice |
|---|---|---|
| 29 | [From Prediction to Decision](https://r-rakib.github.io/optimization-from-zero/29-predict-optimise.html) | [notebook](notebooks/29-predict-optimise.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/29-predict-optimise.ipynb) · [script](scripts/29-predict-optimise.py) |
| 30 | [Learning to Optimise, Neural Networks Meet Solvers](https://r-rakib.github.io/optimization-from-zero/30-learning-to-optimise.html) | [notebook](notebooks/30-learning-to-optimise.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/30-learning-to-optimise.ipynb) · [script](scripts/30-learning-to-optimise.py) |
| 31 | [Language Models as Modelling Assistants](https://r-rakib.github.io/optimization-from-zero/31-llm-modelling.html) | [notebook](notebooks/31-llm-modelling.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/31-llm-modelling.ipynb) · [script](scripts/31-llm-modelling.py) |
| 32 | [Solvers, Speed, GPUs and Quantum Computers](https://r-rakib.github.io/optimization-from-zero/32-solvers.html) | [notebook](notebooks/32-solvers.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/32-solvers.ipynb) · [script](scripts/32-solvers.py) |

### Part 6. Doing Research

| | Chapter | Practice |
|---|---|---|
| 33 | [Finding a Research Question](https://r-rakib.github.io/optimization-from-zero/33-research-gap.html) | [notebook](notebooks/33-research-gap.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/33-research-gap.ipynb) · [script](scripts/33-research-gap.py) |
| 34 | [Computational Experiments That Convince](https://r-rakib.github.io/optimization-from-zero/34-experiments.html) | [notebook](notebooks/34-experiments.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/34-experiments.ipynb) · [script](scripts/34-experiments.py) |
| 35 | [Writing, Publishing and Being Trusted](https://r-rakib.github.io/optimization-from-zero/35-writing.html) | [notebook](notebooks/35-writing.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/35-writing.ipynb) · [script](scripts/35-writing.py) |
| 36 | [A Complete Research Project](https://r-rakib.github.io/optimization-from-zero/36-research-project.html) | [notebook](notebooks/36-research-project.ipynb) · [Colab](https://colab.research.google.com/github/R-Rakib/optimization-from-zero/blob/main/notebooks/36-research-project.ipynb) · [script](scripts/36-research-project.py) |

## Build the book yourself

The text lives in `chapters/`. `build.py` runs every code cell, and writes the website, the notebooks and the scripts.

```bash
(cd tools && npm install)
pip install -r requirements.txt markdown pygments nbformat nbclient ipykernel black playwright pymupdf
python build.py            # website, notebooks, scripts
python tools/pdf.py        # PDF, needs Google Chrome
```

## About

Put together by Riasad Rahman Rakib, December 2026, with the help of Claude (an AI model by Anthropic). The text and code are original. Nearly all data are artificial. See the [About page](https://r-rakib.github.io/optimization-from-zero/about.html) for what was checked and what was not. Found a mistake? Please open an issue.
