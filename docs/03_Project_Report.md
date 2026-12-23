% Bahria University · BS (CS) · Artificial Intelligence
% AdMatch: A Personalized Advertisement Recommendation System Using a Factorization Machine Built from Scratch
% Final Project Report
% Muhammad Huzaifa (02-134242-050) · Ammar Iftikhar (02-134242-087) · Syed Anoush Raza Jaffery (02-134242-075)
% Lab Engineer: Sir Shahid Khan

# Abstract

AdMatch recommends ads from a fixed catalog of 300 real Taobao ads to a person described by six profile values: gender, age group, consumption level, shopping depth, student status and city level. The recommendation engine is a Factorization Machine (FM) that we implemented from scratch in NumPy: forward pass, binary cross-entropy loss, hand-derived gradients (verified by a numerical gradient check), mini-batch gradient descent with Adagrad, and L2 regularisation. We trained it on 1.72 million impressions from the first seven days of the Taobao ad display/click dataset and tested it once on the eighth day (230,457 impressions).

On the test day the FM reached:

| Metric | FM | Popularity baseline (same list for everyone) |
|---|---|---|
| AUC | 0.5820 | 0.5800 |
| Log loss | 0.2335 | 0.2335 |
| Precision@5 | 0.186 | 0.185 |

A random order scores 0.173 on Precision@5. The FM's AUC gain over popularity is small but statistically reliable (+0.0020, 95% interval +0.0004 to +0.0037). Different profiles receive different lists: 105 distinct top-5 lists from 600 profiles, and changing one value replaces about 1 of the 5 ads on average. The hypothesis is therefore **supported, but weakly**: six coarse profile values do personalise the ranking, yet most of the predictable signal comes from how popular each ad is.

# 1. Introduction

## 1.1 Problem
Platforms show users many ads, and few are clicked: 6.7% in our data. Showing everyone the same popular ads ignores the person. Click-through-rate (CTR) prediction estimates the probability that a given user clicks a given ad. Ranking ads by that probability is how real platforms personalise.

## 1.2 Hypothesis
A user's basic profile values carry enough information for a trained model to rank a fixed set of ads in a personalised way, so that users with different values receive different and more relevant recommendations.

## 1.3 Objectives and status

| Objective (from the proposal) | Status |
|---|---|
| Clean subset of the Taobao data with a fixed ad catalog; features encoded | Done: 300 ads, 1,953,359 rows, 488 one-hot features |
| FM from scratch: forward pass, loss, hand-derived gradients, mini-batch gradient descent | Done: `src/fm.py`; gradient check passes (relative error below 10⁻⁹) |
| Evaluate on unseen test data with AUC, log loss and Precision@K | Done: day 8 held out; metrics implemented by hand in `src/metrics.py` |
| Interface: enter or change values, see top 5 with reasons, before vs after | Done: `app.py` (Streamlit) |

# 2. Dataset

The **Ad Display/Click Data on Taobao.com** dataset was released by Alimama and is available on Kaggle. It has three tables:

| File | Rows | Contents |
|---|---|---|
| `raw_sample.csv` | 26,557,961 | user, timestamp, ad (adgroup_id), slot (pid), clk / nonclk. 8 days: 6–13 May 2017 |
| `user_profile.csv` | 1,061,768 | gender, age level (0–6), consumption level (pvalue 1–3), shopping depth (1–3), occupation (student), city level (1–4) |
| `ad_feature.csv` | 846,811 | category, campaign, advertiser, brand, price |

The data is anonymised: categories and brands are numeric IDs. Age and city are numbered levels with no published ranges, so we show them as "Age level 3" and "City level 2" rather than inventing meanings.

## 2.1 Data preparation (`src/data_prep.py`)

1. **Catalog.** In a first pass we count how often each ad was shown on each day (806,874 distinct ads). The 300 ads shown most often on the **training days only** form the fixed catalog. The test day plays no part in this choice.
2. **Filtering.** In a second pass we keep only impressions of the catalog ads: 2,054,994 rows. The 1.1 GB file is read in chunks of 2 million rows.
3. **Joining.** We join the user and ad tables. 101,635 impressions of users with no profile are dropped, leaving **1,953,359 rows from 447,195 users**.
4. **Missing values** are kept as their own value, "unknown", rather than dropped:

   | Field | Rows with "unknown" |
   |---|---|
   | Consumption level | 50.0% |
   | City level | 25.9% |
   | Brand | 46.9% |

5. **Price** is grouped into five equal-count ranges: ¥2–89, ¥89–129, ¥129–179, ¥179–331, ¥331–999.
6. **One-hot encoding.** Every (field, value) pair is one column: 488 in total, across 6 user fields and 4 ad fields (ad ID, category, brand, price range). Each row has exactly one active column per field, so we store the 10 active column numbers instead of a sparse 488-wide row.
7. **Columns not used:**
   - `nonclk` is 1 − clk, so using it would leak the answer.
   - `pid` (the ad slot) has no counterpart for a person using the interface.
   - The user ID is not used either, so the model works for anyone.

![Missing values, kept as "unknown"](../reports/figures/eda_missing.png)

# 3. Data analysis (`src/eda.py`)

The overall click rate is **6.67%**. No single value changes it much:

| Value | Click rate |
|---|---|
| Age level 1 | 7.8% |
| Age level 4 | 6.1% |
| Students | 7.3% |
| Non-students | 6.6% |
| Price ¥129–179 | 7.1% |
| Price ¥179–331 and ¥331–999 | 6.3% each |
| Female | 6.7% |
| Male | 6.4% |

The click rate also falls across the week, from 6.98% on 6 May to 6.32% on 13 May, which matters for calibration (Section 6.3). Users saw on average 2.0 catalog ads per day, and only 7.1% of user-days had five or more. This limits how many users Precision@5 can be measured on.

![Click rate by each value, and impressions per day](../reports/figures/eda_click_rates.png)

These small single-value effects are the reason for using a model that combines values, especially user-value × ad-feature pairs.

# 4. Model: Factorization Machine (`src/fm.py`)

## 4.1 Formula
For a row with active one-hot features x, the FM score is

ŷ = w₀ + Σᵢ wᵢ + Σᵢ<ⱼ ⟨vᵢ, vⱼ⟩,  p = σ(ŷ)

- w₀ is a global bias.
- wᵢ is a weight per feature.
- vᵢ ∈ ℝᵏ is an embedding per feature.

The dot product of two embeddings is the strength of the interaction between those two values. Because a pair's weight is factorised into two vectors, the model can estimate interactions for pairs that rarely occur together. With 488 features there are about 119,000 possible pairs, too many to learn one weight each.

The pair sum is computed in O(nk) with

Σᵢ<ⱼ ⟨vᵢ, vⱼ⟩ = ½ Σ_f [(Σᵢ v_{i,f})² − Σᵢ v_{i,f}²]

## 4.2 Loss and gradients
For each row we minimise binary cross-entropy plus L2 regularisation on the parameters it uses:

L = −[y log p + (1−y) log(1−p)] + ½λ(Σᵢ wᵢ² + Σᵢ ‖vᵢ‖²)

With g = p − y (the derivative of the loss with respect to ŷ):

| Parameter | Gradient |
|---|---|
| Bias | ∂L/∂w₀ = g |
| Feature weight | ∂L/∂wᵢ = g + λwᵢ |
| Embedding | ∂L/∂vᵢ = g·(s − vᵢ) + λvᵢ, where s = Σⱼ vⱼ is the sum of the row's active embeddings |

For a mini-batch, contributions are averaged and scatter-added into the rows of the features they belong to (`np.bincount`).

## 4.3 Gradient check
`tests/test_gradients.py` compares every analytic gradient with the central difference (L(θ+h) − L(θ−h))/2h, using h = 10⁻⁶ in float64:

| k | w₀ | w | V |
|---|---|---|---|
| 0 | 7.7×10⁻¹² | 4.3×10⁻¹⁰ | — |
| 3 | 4.4×10⁻¹¹ | 2.7×10⁻¹⁰ | 6.3×10⁻¹⁰ |
| 8 | 1.6×10⁻¹⁰ | 3.2×10⁻¹⁰ | 7.0×10⁻¹⁰ |

The table shows the maximum relative error for each parameter group. A second test confirms that the fast pair formula equals the explicit double loop.

## 4.4 Optimisers
- **Plain mini-batch SGD:** θ ← θ − η∇L.
- **Adagrad:** each parameter's step is η/√(Σ past g²). Frequent features such as "gender = Female" quickly get small steps, while rare brands keep larger ones.

Logistic regression is the same model with k = 0. We use it as a baseline to measure what the pair terms add.

# 5. Training (`src/train.py`)

## 5.1 Time split
| Stage | Train on | Evaluate on |
|---|---|---|
| Tuning | Days 1–6 (6 – 11 May) | Day 7 (12 May), validation |
| Final | Days 1–7, 1,722,902 rows | Day 8 (13 May), 230,457 rows, **used once** |

A random split would let the model learn from later days and be tested on earlier ones. Mini-batch size is 1,024. Each tuning run stops when validation AUC has not improved for 2 epochs (at most 12 epochs).

## 5.2 Settings search (validation day 7)

| k | Optimiser | Learning rate | L2 | Best epoch | Val AUC | Val log loss |
|---|---|---|---|---|---|---|
| 8 | Adagrad | 0.02 | 10⁻⁵ / 10⁻⁴ / 10⁻³ | 11 | 0.5881 / 0.5881 / 0.5879 | 0.2346 |
| 8 | Adagrad | 0.05 | 10⁻⁵ / 10⁻⁴ / 10⁻³ | 4 / 4 / 6 | 0.5879 / 0.5880 / 0.5881 | 0.2344 |
| 8 | Adagrad | 0.1 | 10⁻⁵ / 10⁻⁴ / 10⁻³ | 2 / 4 / 4 | 0.5862 / 0.5863 / 0.5872 | 0.2345–0.2346 |
| 0 (logistic reg.) | Adagrad | 0.05 | 10⁻³ | 1 | 0.5865 | 0.2346 |
| 4 | Adagrad | 0.05 | 10⁻³ | 4 | 0.5881 | 0.2344 |
| **16** | **Adagrad** | **0.05** | **10⁻³** | **4** | **0.5882** | **0.2344** |
| 32 | Adagrad | 0.05 | 10⁻³ | 4 | 0.5878 | 0.2344 |
| 8 | SGD | 0.5 | 10⁻³ | 11 | 0.5861 | 0.2363 |
| 8 | SGD | 2.0 | 10⁻³ | 4 | 0.5854 | 0.2374 |

Chosen: **k = 16, Adagrad, learning rate 0.05, L2 = 10⁻³, 4 epochs.** Differences between FM settings are tiny (0.586–0.588). Adagrad clearly beat plain SGD on log loss, and every FM with k ≥ 4 beat logistic regression on the validation day.

## 5.3 Loss curves

![Chosen tuning run: training vs validation loss, and validation AUC](../reports/figures/loss_validation.png)

Training loss falls slowly and validation loss is flat, with validation AUC peaking at epoch 4. The gap between the two loss curves is **not** overfitting: day 7 simply has fewer clicks (6.38%) than the training-day average (about 6.8%), and log loss is lower when clicks are rarer. With 488 × 17 + 1 = 8,297 parameters and 1.7 million rows, the model has little room to memorise. L2 and the 4-epoch stop control the rest.

![Final model: trained on days 1–7, evaluated on day 8 (epochs fixed in advance)](../reports/figures/loss_final.png)

Each epoch takes about 6 seconds on a CPU laptop.

# 6. Evaluation on the test day (`src/evaluate.py`)

## 6.1 Results

| Model | AUC | Log loss | P@1 | P@3 | P@5 |
|---|---|---|---|---|---|
| Global click rate (same score for all) | 0.5000 | 0.2357 | 0.616 | 0.271 | 0.172 |
| Popularity: each ad's training click rate, same list for everyone | 0.5800 | 0.2335 | 0.652 | 0.286 | 0.185 |
| Logistic regression (FM, k = 0) | 0.5805 | 0.2335 | 0.654 | 0.285 | 0.184 |
| **Factorization Machine (k = 16)** | **0.5820** | **0.2335** | **0.654** | **0.287** | **0.186** |
| Random order (same users) | — | — | 0.614 | 0.270 | 0.173 |

**How Precision@K is measured:** for each test user with at least K impressions and at least one click, the user's impressions are sorted by score and the share clicked among the top K is averaged. That covers 13,196 users for K = 1, 4,781 for K = 3 and 2,170 for K = 5. Ties are broken at random.

**Are the differences real?** We used a bootstrap over test users (200 resamples):

| Comparison | AUC difference | 95% interval | Reliable? |
|---|---|---|---|
| FM − Popularity | +0.0020 | [+0.0004, +0.0037] | Yes |
| FM − Logistic regression | +0.0015 | [−0.0001, +0.0029] | Borderline, just includes 0 |

![Model comparison: AUC and Precision@5](../reports/figures/model_comparison.png)

![ROC curves on the test day](../reports/figures/roc.png)

## 6.2 What the numbers mean
- All learned models clearly beat the constant baseline: AUC 0.58 against 0.50, and P@5 0.185 against 0.173 for a random order. Clicks are partly predictable.
- **Most of that comes from the ads themselves.** Ranking by each ad's own popularity already reaches AUC 0.580. The profile values add +0.002 on top. That gain is statistically reliable but too small to matter much in practice.
- The FM's pair terms add a little over logistic regression (+0.0015 AUC), consistent with the validation day, where every FM beat k = 0.
- An AUC around 0.58 is expected for this input. Six coarse values say little about what someone wants at that moment. Production CTR systems also use a person's browsing and purchase history (this dataset has a separate behaviour log for that), which we left out by design.

## 6.3 Calibration

![Predicted vs actual click rate in 10 groups](../reports/figures/calibration.png)

The predicted probabilities rise in step with the actual click rate: from 4.2% predicted and 3.7% actual in the lowest group, to 11.0% and 9.6% in the highest. So the ordering is right. They are, however, about 0.7 points too high overall: 7.0% predicted against 6.3% actual. That's because the click rate fell during the week and the model learned the average of days 1–7. Retraining more often, or re-centring the bias on the latest day, would fix this.

# 7. Personalisation and example recommendations

## 7.1 Do different values give different lists?
We scored 600 random profiles out of the 1,680 possible combinations:

| Measure | Result |
|---|---|
| Distinct top-5 lists | **105** |
| Distinct #1 ads | 6 |
| Average overlap of two profiles' top 5 (Jaccard) | 0.45 |
| Average overlap with the "ad appeal only" list | 0.56 |

Changing one value at a time, the average number of top-5 ads replaced was:

| Value changed | Ads replaced (of 5) |
|---|---|
| Age group | **1.62** |
| Shopping depth | 0.94 |
| Consumption level | 0.92 |
| Gender | 0.89 |
| City level | 0.86 |
| Student | 0.59 |

![Effect of changing one value on the top 5](../reports/figures/value_effect.png)

Lists clearly change with the values, so the first half of the hypothesis holds. The same three or four very popular ads appear near the top for most people, which matches Section 6.2.

## 7.2 Examples
Profile A: female, age level 3, high consumption, deep shopper, not a student, city level 2.

| # | Ad | Category | Brand | Price | Click chance | Reason (from the model's own terms) |
|---|---|---|---|---|---|---|
| 1 | 749687 | 6407 | 337365 | ¥129–179 | 16.98% | People with your city level 2 tend to click this ad and this brand; popular with all users (top 1%) |
| 2 | 746762 | 669 | 146952 | ¥331–999 | 14.12% | People with consumption level High tend to click brand 146952 and category 669; popular (top 1%) |
| 3 | 684497 | 4292 | 133339 | ¥129–179 | 11.56% | People with age level 3 tend to click category 4292; popular (top 2%) |
| 4 | 698147 | 4521 | 146115 | ¥2–89 | 10.89% | People with consumption level High tend to click this ad; popular (top 1%) |
| 5 | 770130 | 4281 | 255689 | ¥2–89 | 10.05% | People with consumption level High tend to click brand 255689 and this ad |

**Profile B** is the same person with **low** consumption:
- Ad 770130 leaves the list.
- Ad 693407 (¥331–999) enters at #5.
- Ad 698147 moves up to #3, with the reason "people with consumption level Low tend to click this ad and category 4521".

**Profile C** (male student, age level 1, low consumption, shallow shopper, city level 3) shares three ads with A and gets two others: ad 482801 in category 11136 and ad 610477 in category 4281. All three full lists are in `reports/examples.md`.

## 7.3 How the reasons are made
The FM score is an exact sum of parts. Parts that involve only the user's values are the same for every ad, so they cannot change the order and are left out. For each recommended ad we take the two largest positive user-value × ad-feature terms and phrase them as "people with your … tend to click …". If the ad's own score (its weights plus the pairs among its own features) is in the top 20% of the catalog, we add "popular with all kinds of users". The reasons are therefore the model's real arithmetic. They describe learned associations, not causes.

# 8. Interface (`app.py`)

The Streamlit page has a dropdown for each of the six values. It shows:
- the top 5 ads (category, brand, price range, predicted click chance and reason)
- after any change, the previous and new lists side by side, with each ad marked "new in list", "moved up / down n", "same place" or "left the list", plus a count of entered / left / moved
- an expandable table of the user × ad terms behind the #1 ad's score

Nothing the user enters is stored. Scoring all 300 ads takes milliseconds.

![The interface after changing consumption level from Medium to High](../reports/figures/app_screenshot.jpg)

# 9. Discussion

## 9.1 Hypothesis
**Supported, but weakly.**
- The values do change the recommendations: 105 distinct lists, and about one ad in five replaced per changed value.
- The personalised model is measurably better than one list for everyone: +0.0020 AUC with a 95% interval above zero, and higher P@3 and P@5.
- The improvement is small. Six coarse values are a weak description of a shopper, and ad popularity carries most of the signal.

## 9.2 Strengths
- Real, large public data; all modelling code written by us in NumPy; gradients verified numerically.
- Honest evaluation: a time split, settings chosen on a validation day, the test day used once, three baselines, and confidence intervals.
- Works for anyone (no user ID), fast on a CPU, and every recommendation comes with a reason taken from the model itself.

## 9.3 Weaknesses
- Small gain over popularity; AUC 0.58.
- 300 ads and 8 days only; a single test day.
- Probabilities about 0.7 points too high because of the downward trend in clicks.
- Ads are anonymous IDs, so the interface can't show products.
- A click is only a rough signal of interest.
- Precision@5 covers only the 2,170 users with five or more impressions and a click on the test day.

## 9.4 Ethics and privacy
- Only the anonymised public dataset is used, and nothing entered in the interface is stored.
- Gender is an input, as stated in the proposal, and it does change recommendations (0.89 ads of 5 on average). In a real product this could reinforce stereotypes about which products are "for" whom. It should be reviewed, for example by retraining without gender and measuring the cost in accuracy.
- Age, city and consumption level raise similar questions.

## 9.5 Future work
- Add user behaviour history from the dataset's behaviour log, such as recently browsed categories.
- Field-aware FM or DeepFM.
- More ads and more days, with rolling retraining to fix calibration.
- Retrain without gender and compare.
- An online A/B test.

# 10. Conclusion
We built a complete ad recommender on real data with a Factorization Machine written from scratch, and checked its gradients numerically. It beats every baseline we tested on an unseen later day: AUC 0.5820 against 0.5800 for popularity and 0.5805 for logistic regression. It produces different, explained recommendations for different profiles. The main lesson is quantitative: basic profile values personalise ad rankings only slightly, and better personalisation needs richer signals about the person.

# 11. Team contributions

| Member | Main contribution |
|---|---|
| Muhammad Huzaifa | Programming and model development |
| Ammar Iftikhar | Data preparation and testing |
| Syed Anoush Raza Jaffery | Documentation and presentation |

As stated in the proposal, every member took part in all activities.

# References
1. S. Rendle, "Factorization Machines," *IEEE International Conference on Data Mining (ICDM)*, 2010.
2. Alimama, "Ad Display/Click Data on Taobao.com," Kaggle dataset (uploaded by Pavan Sanagapati).
3. J. Duchi, E. Hazan, Y. Singer, "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization," *Journal of Machine Learning Research*, 2011 (Adagrad).

# Appendix: how to run

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_all.sh                    # gradient check, data prep, analysis, tuning + training, evaluation
.venv/bin/streamlit run app.py  # interface at http://localhost:8501
```
