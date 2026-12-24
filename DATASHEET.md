# Datasheet — Bayesian Black-Box Optimisation (BBO)

**Author and maintainer:** Tushar Tyagi  
**Programme:** Imperial College London Professional Certificate in Artificial Intelligence and Machine Learning  
**Version:** 1.0 — Round 10 preparation (24 December 2026)  
**Data cut-off:** Nine completed query rounds; round-ten outcomes are not yet available.

## 1. Motivation

I assembled this dataset to investigate how Bayesian optimisation can maximise unknown objective functions with a very limited evaluation budget. The capstone involves eight synthetic black-box functions, each returning a single numerical score. Their mathematical expressions and gradients are unavailable.

The dataset combines the course-provided starter observations with the results of my sequential experiments. It supports Gaussian Process (GP) surrogate modelling, uncertainty assessment, acquisition-function selection and analysis of optimisation progress. As an FPGA and digital signal processing engineer, I am interested in transferring these principles to expensive engineering experiments, such as tuning hardware configurations for accuracy, latency, power and resource utilisation.

## 2. Composition

Each observation is an input–output pair (x, y), where x is a real-valued vector and y is the corresponding scalar objective returned by the capstone evaluation system. Higher outputs are preferable, including when outputs are negative. The eight functions are independent optimisation tasks with different dimensions and score scales.

| Function | Input dimensions | Initial observations | New completed observations | Total available | Input array shape |
|---|---:|---:|---:|---:|---|
| 1 | 2 | 10 | 9 | 19 | (19, 2) |
| 2 | 2 | 10 | 9 | 19 | (19, 2) |
| 3 | 3 | 15 | 9 | 24 | (24, 3) |
| 4 | 4 | 30 | 9 | 39 | (39, 4) |
| 5 | 4 | 20 | 9 | 29 | (29, 4) |
| 6 | 5 | 20 | 9 | 29 | (29, 5) |
| 7 | 6 | 30 | 9 | 39 | (39, 6) |
| 8 | 8 | 40 | 9 | 49 | (49, 8) |
| **Total** | — | **175** | **72** | **247** | — |

The original data are supplied in NumPy binary files, `initial_inputs.npy` and `initial_outputs.npy`, under each function's starter-data directory. Weekly inputs and paired outputs are recorded in numerical arrays in Jupyter notebooks. For each function, the combined input array has shape (n, d), and the output array is flattened to (n,). New submissions use six-decimal coordinates from 0.000000 to 0.999999 inclusive, separated by hyphens without spaces.

The dataset contains synthetic numerical values, not personal or demographic data. There are no known missing outcomes in the recorded nine completed rounds, but the records have not been independently reconciled against every original portal export. Round-ten queries must not be counted as labelled observations until their outputs arrive.

### Coverage and gaps

The dataset is small and adaptively sampled, not a representative random sample of the complete domain. Promising areas have received more evaluations than less promising ones. Function 2 has several observations near x1 = 0.7, Function 5 is concentrated near upper boundaries, and Functions 7–8 have increasingly localised searches. Higher-dimensional spaces remain sparsely covered despite their larger initial datasets. Function 1 also has extreme output magnitudes, ranging from near-zero values to much larger negative observations.

## 3. Collection process

The initial observations were supplied by the programme. I do not know the exact mechanism used to generate them or the internal implementation of the objective functions.

I collected subsequent observations over nine weekly/module-based query rounds during the capstone (October–December 2026). Each round permitted one new evaluation per function. I used the following iterative procedure:

1. Load all starter observations and append the previously returned weekly input–output pairs.
2. Train GP surrogates on the accumulated observations for each function.
3. Generate admissible global and local candidate points using grids, Sobol sampling and, in later rounds, samples around promising observations.
4. Compare predictions, uncertainty, acquisition scores and distance from existing observations; select one query per function.
5. Submit the formatted input to the course portal, record the returned objective value and update the dataset for the next round.

Early rounds emphasised Upper Confidence Bound (UCB). Later rounds introduced kernel and hyperparameter searches, output transformations, leave-one-out cross-validation (LOOCV), probability of improvement (PI), expected improvement (EI), calibration checks and agreement across several surrogate models.

The adaptive sampling process means observations depend on earlier modelling decisions. Predictions for unevaluated candidates are not treated as ground-truth data.

## 4. Preprocessing and uses

I retain the original observed outputs and preserve numerical precision, including scientific notation. Inputs are already bounded, so no additional feature rescaling is necessary for the current GP approach. Input dimensions, input bounds, matching row counts, finite values and duplicates should be checked when appending each new round.

For modelling, I use output normalisation and compare original outputs with monotonic signed square-root, fourth-root and logarithmic transformations where appropriate. For Function 1, signed-log representations with different epsilon values help distinguish extremely small positive and negative outputs. They preserve objective ordering but change the geometry and scale of errors. These transformations are modelling choices, not replacements for raw observations. An inverse-transformed predictive location is not generally an original-scale expected value.

**Known data-quality issue to resolve:** the historical Function 8, round-four seventh coordinate appears as 0.218740 in the earlier recorded query and 0.218830 in a later reconstruction. The portal export should be used to verify the correct value, followed by regeneration of affected models and results if necessary. No silent correction has been made to the reported run.

**Intended uses:** educational Bayesian optimisation, comparing surrogate and acquisition strategies, investigating sample efficiency, analysing errors and demonstrating reproducible sequential experimentation.

**Inappropriate uses:** inferring the hidden objective formula or certified global optimum, comparing raw scores between different functions, treating adaptive observations as an unbiased benchmark, training unrelated predictive models, or drawing conclusions about safety-critical systems or human populations.

## 5. Distribution and maintenance

The documentation is intended for my public [capstone GitHub repository](https://github.com/tushartyagi90/Applied_Capstone_Imperial). The starter data and cumulative feedback originate from the course materials and evaluation portal; access may require programme enrolment. See [Mini-lesson 12.8](https://classroom.emeritus.org/courses/18642/pages/mini-lesson-12-dot-8-data-and-descriptions-of-functions-for-bayesian-optimisation-competition) for the original data source.

The programme's redistribution licence for starter files and returned outputs has not been established. Public availability of project documentation does not imply permission to redistribute course-owned materials. Before publishing raw data, I will verify the applicable course terms. No independent open-data licence is asserted.

I maintain the notebooks, data records and this datasheet. Future results should be appended rather than overwritten; corrections should be recorded with provenance and dates. For reproducibility, I should retain original exports, exact query strings, model configurations, random seeds, dependency versions and the corresponding Git commit. The datasheet should be updated when new outcomes, corrections or methodological changes occur.

See also: [Model card](MODEL_CARD.md).

**Framework:** Module 21, [Mini-lesson 21.1 — Developing a datasheet](https://classroom.emeritus.org/courses/18642/pages/mini-lesson-21-dot-1-developing-a-datasheet); project README and Capstone Project FAQs.
