# Applied_Capstone_Imperial
## Capstone project for the professional certification in AI and ML by Imperial College. This demonstrates application of ML techniques on real world problems.
### Bayesian Black-Box Optimisation
#### Project overview
This project involves eight black-box functions whose mathematical expressions and gradients are unknown. Given a small initial dataset for each function, the task is to choose new inputs that maximise their outputs. The central idea is to fit a surrogate model to observed input-output pairs and use its predictions and uncertainty estimates to decide which point to evaluate next. This is useful in real-world machine learning and engineering when experiments, simulations, or hyperparameter evaluations are costly and exhaustive search is impractical.
As an FPGA firmware and digital signal processing engineer, I am interested in applying similar data-efficient optimisation methods to engineering design trade-offs, such as latency, numerical accuracy, power consumption, and hardware resource utilisation.
#### Inputs and Outputs
Each function accepts a vector of real-valued inputs and returns one scalar objective value: Initial observations are supplied as initial_inputs.npy and initial_outputs.npy files for each function. New queries are submitted as hyphen-separated coordinates with six decimal places. The evaluation system returns a numerical function value, which is added to the observations for the next optimisation round. The score can be positive or negative, higher is better.
#### Challenge Objectives
The goal is to maximise each of the eight functions:
Key constraints are:
Limited evaluations: only one new query per function per week.
Delayed feedback: the result of a query is received in a later round.
Unknown function structure: no analytical formula or gradient is provided.
Variable dimensionality: search spaces range from 2D to 8D
Progress is measured by the best observed output for each function. Because the true global maximum is unknown, an improved observed score is evidence of progress, not proof of global optimality.
#### Technical approach
I use Bayesian Optimisation with Gaussian Process (GP) regression to model the eight unknown functions and identify promising inputs.
Strategy Across the First Three Rounds
Round 1: Trained GP models using the initial datasets and selected new queries using the Upper Confidence Bound (UCB) acquisition function.
Round 2: Incorporated the first round of results, retrained the models and refined the queries based on predicted performance and uncertainty.
Round 3: Used all available observations, generated candidate points using grid searches or Sobol sampling, and compared different UCB exploration parameters to select the next queries.
#### Machine Learning Methods
I use GP regression with an RBF kernel to estimate both the predicted output (μ) and uncertainty (σ). I currently use a fixed kernel length scale and select the exploration parameter using heuristics rather than systematic hyperparameter tuning. I may investigate other regression methods or Support Vector Machines (SVMs) to identify high-performing regions. However, GP regression is particularly suitable because it provides uncertainty estimates for Bayesian Optimisation.
Exploration vs Exploitation
I balance exploration and exploitation using:
A smaller κ prioritises promising regions, while a larger κ encourages exploration of uncertain regions. My approach is to compare multiple values, avoid repeating previous queries, and select candidates that balance predicted performance with useful exploration.
