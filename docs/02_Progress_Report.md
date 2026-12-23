% Bahria University · BS (CS) · Artificial Intelligence
% AdMatch: Project Progress Report
% A Personalized Advertisement Recommendation System Using a Factorization Machine Built from Scratch
% Muhammad Huzaifa (02-134242-050) · Ammar Iftikhar (02-134242-087) · Syed Anoush Raza Jaffery (02-134242-075)
% Lab Engineer: Sir Shahid Khan

# 1. Summary of progress

All four objectives in the proposal are complete:
- the data subset and ad catalog
- the from-scratch Factorization Machine with a verified gradient
- evaluation on an unseen day
- the interactive interface

What remains is final polishing of the report and preparing the presentation.

| Objective | Planned week | Status |
|---|---|---|
| Download, clean, select ad catalog, data analysis, feature encoding | Week 1 | Complete |
| FM implementation, gradient check, training | Week 2 | Complete |
| Tuning, evaluation, recommendation / value-change / reason logic | Week 3 | Complete |
| Interface, testing, report, presentation | Week 4 | Interface and testing complete; report drafted; presentation in progress |

# 2. Work completed

## Week 1: data
- Downloaded the Taobao ad display/click dataset from Kaggle (26,557,961 impressions, 6–13 May 2017, 1.14 million users).
- Read the 1.1 GB click log in chunks of 2 million rows. Selected the 300 most-shown ads on the training days as the fixed catalog, which gave 2,054,994 impressions.
- Joined user and ad details. Dropped 101,635 impressions of users with no profile. Result: **1,953,359 rows, 447,195 users, click rate 6.67%**.
- Kept missing values as "unknown":

  | Field | Rows with "unknown" |
  |---|---|
  | Consumption level | 50.0% |
  | City level | 25.9% |
  | Brand | 46.9% |

- Grouped price into five ranges, and one-hot encoded everything into 488 features.
- Data analysis showed only small single-value effects on the click rate (6.1–7.8% across age levels, 7.3% for students against 6.6% for others), and a falling click rate during the week.

## Week 2: model
- Implemented the FM in NumPy (`src/fm.py`): forward pass with the O(nk) pair identity, binary cross-entropy with L2, hand-derived gradients, plain SGD and Adagrad.
- **Gradient check passed:** the maximum relative error between analytic and numerical gradients was below 10⁻⁹ for k = 0, 3 and 8.
- Tested the full pipeline first on a small fake dataset in the same format, with two hidden patterns. The FM recovered both before we moved to the real data.

## Week 3: tuning, evaluation and recommendation logic
- **Time split:**
  - Tuning trains on days 1–6 and validates on day 7.
  - The final model trains on days 1–7 and is tested once on day 8.
- Searched learning rate, L2 strength, embedding size k and optimiser (15 runs). Chosen: **k = 16, Adagrad, learning rate 0.05, L2 = 10⁻³, 4 epochs**, with validation AUC 0.5882.
- Wrote AUC, log loss, ROC and Precision@K by hand, plus a bootstrap confidence interval.
- **Test-day results:** FM AUC **0.5820**, against 0.5800 for popularity (same list for everyone) and 0.5805 for logistic regression. The gain over popularity is +0.0020, with a 95% interval of +0.0004 to +0.0037. Precision@5 is 0.186, against 0.173 for a random order.
- Built the top-5 ranking, the before/after comparison, and reasons taken from the FM's user × ad pair terms.

## Week 4: interface and testing
- Built the Streamlit interface: six dropdowns, top 5 with reasons, before/after columns marking ads as entered, moved or left, and a breakdown of the #1 ad's score.
- Tested it in the browser with the real model.
- Automated tests: gradient check, pair-formula check, and metric checks against hand-worked examples.

# 3. Problems faced and how we solved them

| Problem | Solution |
|---|---|
| 1.1 GB click log on 8 GB laptops | Two chunked passes: count first, then keep only catalog ads |
| Half the users have no consumption level | Kept "unknown" as its own value instead of dropping half the data |
| Only 6.7% clicks, so accuracy is misleading | Used AUC, log loss and Precision@K, with baselines and confidence intervals |
| Precision@K initially favoured a constant score, because ties were broken by row order | Ties are now broken at random; the constant baseline then equals the random-order value, as it should |
| Validation loss lower than training loss looked strange | Explained by fewer clicks on day 7 (6.38%) than on the training days, not by an error |
| Predicted probabilities about 0.7 points too high on the test day | The click rate fell during the week. Documented; retraining on recent days would fix it |

# 4. Remaining work
- Final proofreading of the project report and adding the signed cover.
- Presentation slides and a live demonstration of the interface.
- Optional, if time allows: retrain without gender to measure its effect.

# 5. Individual contributions so far

| Member | Work done |
|---|---|
| Muhammad Huzaifa | FM implementation, gradients and gradient check, training and tuning, recommendation and reason logic |
| Ammar Iftikhar | Dataset download and preparation, data analysis, testing of the pipeline and interface |
| Syed Anoush Raza Jaffery | Documentation (proposal, progress report, final report), presentation |

Every member reviewed and understood all parts.
