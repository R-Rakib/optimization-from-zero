# About this book

*Optimization from Zero* was put together by **Riasad Rahman Rakib** in December 2026. It was written with the help of Claude, an AI model made by Anthropic. The text, the figures and the code are new and were made for this book. No text was copied from the books and papers that are listed.

**What was checked.** Every code cell that is not marked "Not run for this book" was run before publication, and the printed results are its real output. Python 3.13, HiGHS 1.13, OR-Tools 9.15, cvxpy 1.10, pymoo 0.6, SimPy 4.1, NetworkX 3.7, scikit-learn 1.9 and PyTorch 2.16 were used. Where possible, a result was checked in a second way: an own simplex against a solver, a formula against a simulation, a decomposition against the full model.

**What was not checked.** The classic papers in the "Read next" lists are cited from general knowledge, and not every volume and page was compared with the publisher's website. Before you cite one in your own work, open it and check the details. The gap table in Chapter 33 is a short personal reading.

**What to keep in mind.** Nearly all data are artificial, made by a generator with a fixed seed. So the **methods** carry over to real problems, but the **numbers** do not. When a solver stops at a time limit, a faster or slower computer may find a slightly different plan. If you find a mistake, please open an issue on [GitHub](https://github.com/R-Rakib/optimization-from-zero/issues).

## Books for deeper study

- H. P. Williams, *Model Building in Mathematical Programming*, 5th edition (Wiley, 2013)
- D. Bertsimas and J. N. Tsitsiklis, *Introduction to Linear Optimization* (Athena Scientific, 1997)
- L. A. Wolsey, *Integer Programming*, 2nd edition (Wiley, 2020)
- R. K. Ahuja, T. L. Magnanti and J. B. Orlin, *Network Flows* (Prentice Hall, 1993)
- S. Boyd and L. Vandenberghe, *Convex Optimization* (Cambridge, 2004)
- J. R. Birge and F. Louveaux, *Introduction to Stochastic Programming*, 2nd edition (Springer, 2011)
- M. L. Pinedo, *Scheduling*, 6th edition (Springer, 2022)
- P. Toth and D. Vigo, *Vehicle Routing*, 2nd edition (SIAM, 2014)
- L. V. Snyder and Z.-J. M. Shen, *Fundamentals of Supply Chain Theory*, 2nd edition (Wiley, 2019)
- W. B. Powell, *Reinforcement Learning and Stochastic Optimization* (Wiley, 2022)

## Where the news came from

For the chapters on recent topics (closed loops, resilience, learning, language models, GPU solvers), reviews and papers from 2024 to 2026 were searched on the web and in scholarly databases. They are linked in the "Read next" part of each chapter. These fields move quickly, so look for newer reviews before you begin a project.
