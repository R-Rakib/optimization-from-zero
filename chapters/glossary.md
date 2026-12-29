# Glossary

Short meanings of the words that matter most. The number shows the chapter that explains the word.

| Word | Meaning | Chapter |
|---|---|---|
| **Ablation study** | Switching off one part of a method at a time to see what it contributes | 34 |
| **AHP** | A way to get weights from pairwise comparisons | 13 |
| **ALNS** | A heuristic that destroys and repairs a part of the plan, and learns which moves work | 14 |
| **Benders decomposition** | A master problem guesses, and an easy subproblem teaches it with cuts | 15 |
| **Big-M** | A large number that switches a rule on or off with a binary variable | 5 |
| **Bilevel problem** | One optimisation inside the rules of another: leader and follower | 21 |
| **Binary variable** | A decision that is 0 or 1 | 1, 5 |
| **Bound** | A value that the optimum cannot beat | 6 |
| **Branch and bound** | Splitting a problem and throwing away parts that cannot win | 6 |
| **Budget of uncertainty** | How many values may take their worst case together | 19 |
| **Bullwhip effect** | Orders vary more and more, the farther we are from the customer | 27 |
| **Chance constraint** | A rule that must hold with a given probability | 18 |
| **Closed-loop supply chain** | Forward and return flows planned together | 25 |
| **Column generation** | Creating useful variables only when they are needed | 16 |
| **Complementary slackness** | A rule with room to spare has the price zero | 4 |
| **Constraint** | A rule that every plan must obey | 1 |
| **Constraint programming** | Solving with logic and deduction, strong for scheduling | 8 |
| **Convex** | Shaped like a bowl; every local optimum is global | 11 |
| **Critical ratio** | The best service level, from the costs of too few and too many | 22 |
| **Cutting plane** | An extra rule that removes fractional solutions only | 6 |
| **CVaR** | The average cost in the worst cases, for example the worst 5% | 18 |
| **Decision-focused learning** | Training a forecast for the quality of the decision | 29 |
| **Decision variable** | A number that the model may choose | 1 |
| **Dominated** | Beaten by another plan in at least one goal and in none better | 12 |
| **Double marginalisation** | Two profit margins make the chain order too little | 27 |
| **Dual price** | The value of one more unit of a limited resource | 4 |
| **Dynamic programming** | Solving a chain of decisions backwards, from the last to the first | 17 |
| **Echelon** | A stage of a supply chain, with everything after it | 22 |
| **ε-constraint method** | One goal is minimised, the others become limits | 12 |
| **EOQ** | The order size that balances ordering and storage costs | 22 |
| **Facility location** | Deciding where to open sites and who is served from where | 10 |
| **Feasible** | Obeys all rules | 1 |
| **Fill rate** | The share of units delivered at once from stock | 22 |
| **Gap** | The distance between the best plan and the bound | 6 |
| **Heuristic** | A method that is usually good and promises nothing | 14 |
| **Hypervolume** | The area that a Pareto front dominates; used to compare fronts | 12 |
| **Infeasible** | No plan obeys all rules | 2 |
| **Inventory routing** | Stock and routes decided together | 9, 28 |
| **KKT conditions** | The signs of an optimum in a problem with rules | 11 |
| **Lagrangian relaxation** | Turning a difficult rule into a price | 16 |
| **Linear programme (LP)** | A model with straight lines only | 1 |
| **Little's law** | Units in the system = arrival rate × time in the system | 20 |
| **Lot sizing** | How much to produce at once, when starting costs something | 23 |
| **Markov decision process** | Decisions over time, when chance has a part | 17 |
| **McCormick envelope** | Four planes around a product of two variables | 11 |
| **Metaheuristic** | A general recipe for leaving local optima | 14 |
| **MILP** | A linear model in which some variables must be whole | 1, 5 |
| **Nash equilibrium** | Nobody can improve alone | 21 |
| **Newsvendor** | One order before an uncertain demand | 22 |
| **NP-hard** | No known method is fast for all large cases | 5 |
| **Objective** | What is made as small or as large as possible | 1 |
| **p-median** | Placing p sites for the smallest average distance | 10 |
| **Pareto front** | All plans that nobody beats in every goal | 12 |
| **PDLP** | A first-order method for very large LPs, good for GPUs | 32 |
| **Performance profile** | A curve that shows how often a method is close to the best | 34 |
| **Pricing problem** | The search for a new useful column | 16 |
| **Progressive hedging** | Scenarios are solved alone and pulled together step by step | 18 |
| **Reduced cost** | How far a variable is from being attractive | 4 |
| **Regret** | The extra cost of deciding without knowing the truth | 29 |
| **Relaxation** | The easier problem that appears when rules are dropped | 5 |
| **Resilience** | Losing performance in a shock and recovering quickly | 26 |
| **Return rate** | The share of sold products that come back | 25 |
| **Ripple effect** | A failure that travels down the chain | 26 |
| **Robust optimisation** | A plan that works for every value in a set | 19 |
| **Rolling horizon** | Plan several periods, do the first, plan again | 23 |
| **SAA** | Replacing a distribution by samples | 18 |
| **Safety stock** | Stock against surprises | 22 |
| **Scenario** | One possible future | 18 |
| **Shapley value** | A fair share of a common cost or profit | 21 |
| **Simplex method** | Walking from corner to corner of the feasible region | 3 |
| **Simulated annealing** | Accepting worse plans sometimes, less and less often | 14 |
| **SPO+** | A loss function that trains forecasts for decisions | 29 |
| **(s, S) policy** | When the stock is at s or below, fill it up to S | 17 |
| **Subtour** | A small circle that does not visit all cities | 9 |
| **Time to survive** | How long the chain can serve without a failed node | 26 |
| **TOPSIS** | Ranking by the distance to the best and the worst case | 13 |
| **Totally unimodular** | A structure that gives whole solutions for free | 5, 7 |
| **Two-stage model** | Decide, see what happens, react | 18 |
| **Valid inequality** | A rule that all whole-number plans obey anyway | 5, 6 |
| **VIKOR** | Ranking by average regret and worst regret | 13 |
| **VRP** | Finding routes for several vehicles | 9 |
| **VSS** | What we gain by planning with scenarios and not with averages | 18 |
| **Warm start** | Giving the solver a good plan at the beginning | 6, 32 |
| **Wasserstein distance** | How much sand must be moved to turn one distribution into another | 19 |
