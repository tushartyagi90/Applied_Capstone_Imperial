# Model Card — Calibration-aware Gaussian Process Bayesian Optimisation

**Author and maintainer:** Tushar Tyagi  
**Version:** 1.0 — Round 10 preparation (24 December 2026)  
**Model type:** Gaussian Process regression with multi-surrogate Bayesian optimisation  
**Status:** Educational research prototype; nine rounds evaluated, tenth-round candidates selected, outcomes pending.

## 1. Overview and intended use

This approach models eight unknown synthetic functions separately and recommends one new query per function in each weekly capstone round. The goal is to maximise each returned scalar objective using as few expensive evaluations as possible.

Gaussian Processes (GPs) are the primary surrogate because they estimate both predicted performance and uncertainty. The approach is suitable for low-data, bounded, continuous black-box optimisation tasks, including exploratory hyperparameter tuning and engineering design studies. It is not intended to provide certified global optima, safety guarantees, causal explanations, or autonomous decisions in high-stakes applications.

## 2. Model details and evolution

The strategy developed from a single GP and heuristic acquisition function into a calibration-aware comparison of multiple surrogates. The stages below summarise that progression; specific settings differed by function.

| Rounds | Main approach and learning |
|---|---|
| 1 | Established a GP regression baseline with an RBF kernel and UCB acquisition. |
| 2–3 | Appended returned observations, retrained, compared exploration parameters and introduced grid/Sobol candidate searches and duplicate avoidance. |
| 4–6 | Refined promising regions and investigated individual dimensions while comparing exploitation with broader exploration. Prediction errors exposed limitations of relying on a single GP. |
| 7 | Systematically examined kernel types, isotropic versus anisotropic length scales and regularisation, using out-of-sample diagnostics to guide model selection. |
| 8 | Compared original and transformed outputs; used structured LLM-assisted candidate assessment based on numerical diagnostics and historical outcomes. |
| 9 | Streamlined the workflow with multi-model agreement, calibration checks and efficient candidate generation. |
| 10 | Compared original and transformed models, excluded unreliable models when sufficient alternatives existed, and selected candidates through consensus, robust exploitation, EI or controlled exploration. |

### Surrogate and validation

I use Python, NumPy, SciPy and scikit-learn in Jupyter. Candidate GPs include RBF and Matérn kernels (smoothness 1.5 and 2.5), shared or dimension-specific length scales, and alternative alpha regularisation values. Output normalisation and signed transformations are assessed separately. The hyperparameter search evaluates fixed configurations using leave-one-out cross-validation (LOOCV), including efficient analytical implementations. Validation metrics include RMSE, MAE, ranking correlation, errors on weekly and top-five observations, and nominal 95% predictive-interval coverage.

### Acquisition and decision process

Each GP provides a predictive location and uncertainty. UCB combines predicted mean with a weighted uncertainty term; PI estimates the probability of exceeding the incumbent; EI measures the model-based expected positive gain over it. These scores depend on the fitted surrogate and its calibration.

For round ten I compare shortlisted models across the candidate set, using average and minimum percentile ranks, median predictions, disagreement, raw/scaled PI and EI, and candidate distance. I use global Sobol samples and local searches; fixed random seeds support repeatability when recorded. For transformed GPs, inverse-transformed predictions are interpreted as locations (typically medians), not automatically as means. Ranking or acquisition calculations on a consistent original objective scale help avoid misleading comparisons.

Calibration checks compare nominal interval coverage with observed LOOCV residuals and examine uncertainty scaling. Unreliable configurations may be excluded; if too few pass, fallback models are clearly flagged. Such fallback results require caution. Agreement is not independent evidence because all models use the same observations. I combine quantitative diagnostics with historical evidence rather than treating one acquisition score as an unquestionable recommendation.

## 3. Performance

The following are best **observed** values after nine completed rounds. Higher is better; different functions have different objective scales.

| Function | Observations | Best observed output | Best observed input (rounded to six decimals) |
|---|---:|---:|---|
| 1 | 19 | 1.59062803176e-12 | 0.689619-0.740701 |
| 2 | 19 | 0.611205215761 | 0.702637-0.926564 |
| 3 | 24 | -0.000150979465 | 0.604583-0.552115-0.449591 |
| 4 | 39 | 0.353358290883 | 0.430713-0.376302-0.435443-0.378247 |
| 5 | 29 | 8662.405001248 | 0.999999-0.999999-0.999999-0.999999 |
| 6 | 29 | -0.340327421102 | 0.699134-0.309228-0.583697-0.726970-0.104387 |
| 7 | 39 | 3.179841181360 | 0.194369-0.066607-0.492961-0.291381-0.294643-0.696233 |
| 8 | 49 | 9.998562293820 | 0.093404-0.141303-0.117352-0.156715-0.793705-0.488415-0.185928-0.644719 |

Function 1 achieved a substantially higher positive score in round nine, despite an extremely sparse useful signal. Function 5 increased from 1269.54 in round one to 8662.41 in round eight. Function 7 rose from 1.6792 to 3.1798 between rounds one and nine. Function 8 reached 9.99856 in round eight, with increasingly small gains. Functions 2, 4 and 6 have not exceeded their earlier best scores in recent rounds, while Function 3 remains near its round-seven best. These results show uneven progress rather than guaranteed improvement.

### Round-ten decisions

| Function | Selected query | Rationale |
|---|---|---|
| 1 | 0.618716-0.738828 | Consensus of calibrated signed-log models; explore the narrow promising region. |
| 2 | 0.703869-0.631764 | Return to the established high-performing x1 region after unsuccessful broad exploration. |
| 3 | 0.387838-0.559082-0.459916 | Investigate the high-performing x3 region using cross-model consensus. |
| 4 | 0.399630-0.385737-0.400219-0.398658 | Refine the region near previous successful observations; disregard poorly calibrated fallback model in the active ranking. |
| 5 | 0.999999-0.999999-0.999999-0.994998 | Test a small change in x4 near the best boundary point; three models are calibration fallbacks. |
| 6 | 0.690689-0.339870-0.603663-0.764234-0.081355 | Use consensus raw EI near the incumbent to address stagnation. |
| 7 | 0.171465-0.048696-0.626357-0.306051-0.309677-0.750729 | Continue successful directional exploration with all four models predicting improvement. |
| 8 | 0.099691-0.103535-0.141726-0.177679-0.783030-0.535113-0.192444-0.558461 | Use calibrated consensus with controlled local movement; predictions above 10 do not establish the true maximum. |

These are selected candidates, not evaluated results. Function 5's fallback and the Function 8 historical data discrepancy (see [datasheet](DATASHEET.md)) warrant particular caution.

### Evaluation metrics

The primary success metric is the best observed objective as a function of the evaluation budget. I also monitor actual incremental improvement, prospective prediction error on newly returned observations, LOOCV RMSE/MAE, ranking correlation, local/top-five accuracy, interval coverage and calibration. PI and EI are decision scores, not observed performance metrics. No independent holdout is available; LOOCV used for tuning cannot be treated as an unbiased estimate of final model performance.

## 4. Assumptions and limitations

- **Local regularity:** GP kernels assume some degree of smoothness and correlation between nearby inputs. Sharp peaks or discontinuities may violate these assumptions, particularly for Function 1.
- **Stationarity and representativeness:** I assume the objective remains stable over rounds. Adaptive sampling concentrates evidence around previous successes and may overlook distant optima.
- **Uncertainty and overfitting:** Small datasets and extensive hyperparameter searches can produce overoptimistic validation results, unreliable variance estimates and extreme extrapolations. Transformations may distort error magnitudes.
- **Computational and evaluation limits:** Exact GP fitting becomes more expensive with larger datasets; high-dimensional searches cover only a tiny fraction of the domain. Only one true evaluation is available per function per round.
- **No global guarantee:** The true function expressions, maxima and any output bounds are unknown. Neither consensus nor high PI proves that a query improves the incumbent.

## 5. Ethical considerations, transparency and reproducibility

The dataset is synthetic and contains no personal records. Nonetheless, responsible optimisation requires honesty about uncertainty, assumptions, failures and human judgement. I distinguish real evaluations from predicted outcomes, record unsuccessful queries rather than selectively reporting successes, and disclose calibration fallbacks and data-quality issues.

LLM assistance was used to compare candidates and reflect on decisions, not as a substitute for measured objective values or numerical GP computations. The final selection remains subject to human review. In real engineering applications, safety constraints, operational validity, independent validation and domain-expert approval would be necessary before implementing any optimised configuration.

This card is sufficient to explain the approach at a high level, but reproducibility would improve with versioned notebooks, raw query logs, exact configuration grids and weights, calibration thresholds, seeds, package versions and archived candidate tables. These details should accompany the documentation; they should not be inferred from a narrative alone.

**Framework:** Module 21, [Mini-lesson 21.2 — Analysing a model card](https://classroom.emeritus.org/courses/18642/pages/mini-lesson-21-dot-2-analysing-a-model-card); project README, Capstone Project FAQs and recorded round-ten diagnostics.
