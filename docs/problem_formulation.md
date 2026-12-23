# AdMatch: problem formulation

## Brief

| Item | Answer |
|---|---|
| Goal | For a person described by six profile values, rank a fixed catalog of ads so that the ads they are most likely to click come first |
| Input at prediction time | Gender, age level, consumption level, shopping depth, student or not, city level. No user ID, so anyone can use it |
| Output | Top 5 ads from the catalog, each with a predicted click probability and a short reason |
| Success | Ranking quality on a later, unseen day: AUC above the popularity baseline (which gives everyone the same list), better log loss than the baselines, and Precision@5 above a random order. Different values must give different lists (the hypothesis) |
| Constraints | CPU laptop; model in NumPy only; anonymised public data; nothing entered by users is stored |

## Learning task

- **Type:** supervised learning, binary classification (click = 1, no click = 0), used for ranking.
- **One example:** one ad shown to one user (an impression), with the user's six values, the ad's ID, category, brand and price range, and whether it was clicked.
- **Class balance:** about 6.7% clicks, so accuracy is not used (always guessing "no click" would score 93%).
- **Leakage checks:**
  - All features are known before the click happens.
  - The `nonclk` column is just `1 - clk`, so it is dropped.
  - The split is by time: tuning uses days 1–6 to train and day 7 to validate; the final model is tested once on day 8.
  - The catalog is chosen from training-day counts only.
  - The ad position column (`pid`) is not used, because a user of the interface has no position.

## As an agent (PEAS)

| | |
|---|---|
| Performance measure | AUC, log loss and Precision@K on the test day; differences in lists between profiles |
| Environment | A shopping platform's ad slot; users described by profile values; a fixed catalog of 300 ads |
| Actuators | Shows a ranked top-5 list with reasons |
| Sensors | The six profile values the user selects |

**Environment properties:**
- **Partially observable:** six values say little about a person's intent at that moment.
- **Stochastic:** the same person may click or not.
- **Episodic:** each recommendation is independent.
- **Static:** the model does not change while it is being used.
- **Discrete inputs.**
- **Single agent.**
